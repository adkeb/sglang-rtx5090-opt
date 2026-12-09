"""GPU unit tests for single-launch fused_gdn_conv1d_prefill_prepare."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from sglang.srt.layers.attention.linear.kernels.gdn_prefill_fused_prep import (
    fused_gdn_conv1d_prefill_prepare,
)


def _reference_conv1d_prefill_prep(
    mixed_qkv: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    conv_states: torch.Tensor,
    has_initial_state: torch.Tensor,
    cache_indices: torch.Tensor,
    seq_lens: list[int],
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    hq: int,
    hk: int,
    hv: int,
    d: int,
    activation: str | None = "silu",
    eps: float = 1e-6,
    pad_slot_id: int = -1,
):
    T = mixed_qkv.shape[0]
    dim = mixed_qkv.shape[1]
    conv_out = torch.empty((T, dim), dtype=mixed_qkv.dtype, device=mixed_qkv.device)
    new_states = conv_states.clone()
    offset = 0
    for si, slen in enumerate(seq_lens):
        slot = int(cache_indices[si].item())
        use_init = bool(has_initial_state[si].item()) and slot != pad_slot_id
        x = mixed_qkv[offset : offset + slen]  # [slen, dim]
        init = (
            new_states[slot].transpose(0, 1)
            if use_init
            else torch.zeros((3, dim), dtype=mixed_qkv.dtype, device=mixed_qkv.device)
        )
        seq = torch.cat([init, x], dim=0)  # [slen + 3, dim]
        for t in range(slen):
            acc = (
                seq[t].float() * weight[:, 0].float()
                + seq[t + 1].float() * weight[:, 1].float()
                + seq[t + 2].float() * weight[:, 2].float()
                + seq[t + 3].float() * weight[:, 3].float()
            )
            if bias is not None:
                acc = acc + bias.float()
            if activation in ("silu", "swish"):
                acc = F.silu(acc)
            conv_out[offset + t] = acc.to(mixed_qkv.dtype)
        if slot != pad_slot_id:
            new_states[slot].copy_(seq[-3:].transpose(0, 1))
        offset += slen

    q_dim, k_dim = hq * d, hk * d
    q_raw = conv_out[:, :q_dim].view(T, hq, d).float()
    k_raw = conv_out[:, q_dim : q_dim + k_dim].view(T, hk, d).float()
    v_ref = conv_out[:, q_dim + k_dim :].view(T, hv, d)
    q_ref = (q_raw * torch.rsqrt((q_raw * q_raw).sum(dim=-1, keepdim=True) + eps)).to(mixed_qkv.dtype)
    k_ref = (k_raw * torch.rsqrt((k_raw * k_raw).sum(dim=-1, keepdim=True) + eps)).to(mixed_qkv.dtype)
    alpha_ref = torch.exp(-torch.exp(A_log.float()) * F.softplus(a.float() + dt_bias.float()))
    beta_ref = torch.sigmoid(b.float()).to(b.dtype).float()
    return q_ref, k_ref, v_ref, alpha_ref, beta_ref, new_states


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "seq_lens,init_flags,slots,with_bias,act",
    [
        ([64], [False], [0], False, "silu"),
        ([155], [True], [2], True, "silu"),
        ([2, 17, 155, 513], [False, True, True, False], [0, 1, -1, 3], True, "silu"),
        ([33, 41], [True, False], [1, 2], False, None),
    ],
)
def test_fused_gdn_conv1d_prefill_prepare_parity(
    seq_lens: list[int],
    init_flags: list[bool],
    slots: list[int],
    with_bias: bool,
    act: str | None,
):
    device = torch.device("cuda")
    torch.manual_seed(123 + sum(seq_lens))
    hq, hk, hv, d = 4, 4, 8, 128
    dim = (hq + hk + hv) * d
    T = sum(seq_lens)

    mixed_qkv = torch.randn((T, dim), dtype=torch.bfloat16, device=device)
    weight = torch.randn((dim, 4), dtype=torch.bfloat16, device=device) * 0.25
    bias = torch.randn((dim,), dtype=torch.bfloat16, device=device) * 0.1 if with_bias else None
    conv_states = torch.randn((4, dim, 3), dtype=torch.bfloat16, device=device) * 0.5
    has_init = torch.tensor(init_flags, dtype=torch.bool, device=device)
    cache_idx = torch.tensor(slots, dtype=torch.int32, device=device)
    cu = [0]
    for s in seq_lens:
        cu.append(cu[-1] + s)
    query_start_loc = torch.tensor(cu, dtype=torch.int32, device=device)
    a = torch.randn((T, hv), dtype=torch.bfloat16, device=device)
    b = torch.randn((T, hv), dtype=torch.bfloat16, device=device)
    A_log = torch.randn((hv,), dtype=torch.float32, device=device) * 0.2
    dt_bias = torch.randn((hv,), dtype=torch.bfloat16, device=device) * 0.2

    q_ref, k_ref, v_ref, alpha_ref, beta_ref, states_ref = _reference_conv1d_prefill_prep(
        mixed_qkv, weight, bias, conv_states, has_init, cache_idx, seq_lens,
        a, b, A_log, dt_bias, hq, hk, hv, d, activation=act,
    )

    conv_states_got = conv_states.clone()
    q_got, k_got, v_got, alpha_got, beta_got = fused_gdn_conv1d_prefill_prepare(
        mixed_qkv, weight, bias, conv_states_got, has_init, cache_idx,
        query_start_loc, seq_lens, a, b, A_log, dt_bias,
        hq, hk, hv, d, activation=act,
    )

    # Only compare active (non-PAD_SLOT) token slices; kernel intentionally skips PAD_SLOT rows.
    offset = 0
    for slen, slot in zip(seq_lens, slots):
        if slot >= 0:
            s = slice(offset, offset + slen)
            torch.testing.assert_close(q_got[s], q_ref[s], atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(k_got[s], k_ref[s], atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(v_got[s], v_ref[s], atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(alpha_got[s], alpha_ref[s], atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(beta_got[s], beta_ref[s], atol=1e-4, rtol=1e-4)
        offset += slen
    torch.testing.assert_close(conv_states_got, states_ref, atol=0.0, rtol=0.0)
