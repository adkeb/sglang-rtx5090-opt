"""GPU unit tests for GDN wide-verify parallel conv1d and FP32 state rollback commit."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.attention.linear.gdn_wide_verify import (
    GDNWideVerifyScratch,
    commit_gdn_wide_verify,
    gdn_wide_verify_conv1d,
    prewarm_gdn_wide_verify_commit,
)


def _delta_rule_step_ref(state_f32: torch.Tensor, k: torch.Tensor, v: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    """Reference single-step GDN recurrence: state [HV, V, K], k [H, K], v [HV, V], alpha/beta [HV]."""
    hv = state_f32.shape[0]
    h = k.shape[0]
    k_rep = k.repeat_interleave(hv // h, dim=0).float()
    v_f = v.float()
    a = alpha.float().view(hv, 1, 1)
    b = beta.float().view(hv, 1)
    s = state_f32 * a
    pred = torch.einsum("hvk,hk->hv", s, k_rep)
    delta = (v_f - pred) * b
    return s + torch.einsum("hv,hk->hvk", delta, k_rep)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("K", [16, 32, 64, 96, 128])
def test_gdn_wide_verify_conv1d_bit_exact(K: int):
    device = torch.device("cuda")
    torch.manual_seed(42 + K)
    dim = 512
    mixed_qkv = torch.randn((K, dim), dtype=torch.bfloat16, device=device)
    conv_states = torch.randn((4, dim, 3), dtype=torch.bfloat16, device=device)
    weight = torch.randn((dim, 4), dtype=torch.bfloat16, device=device)
    bias = torch.randn((dim,), dtype=torch.bfloat16, device=device)
    slot = torch.tensor([2], dtype=torch.int64, device=device)

    conv_phys = torch.zeros((1, K + 2, dim), dtype=torch.bfloat16, device=device)
    out = torch.empty((K, dim), dtype=torch.bfloat16, device=device)
    gdn_wide_verify_conv1d(
        mixed_qkv=mixed_qkv,
        conv_states=conv_states,
        weight=weight,
        bias=bias,
        activation="silu",
        state_indices=slot,
        conv_phys_layer=conv_phys,
        out=out,
    )

    # Reference 4-tap causal conv1d + SiLU + sliding state window
    init = conv_states[2].transpose(0, 1)  # [3, dim]
    seq = torch.cat([init, mixed_qkv], dim=0)  # [K + 3, dim]
    ref_out = torch.empty_like(out)
    for t in range(K):
        acc = (
            seq[t].float() * weight[:, 0].float()
            + seq[t + 1].float() * weight[:, 1].float()
            + seq[t + 2].float() * weight[:, 2].float()
            + seq[t + 3].float() * weight[:, 3].float()
            + bias.float()
        )
        ref_out[t] = F.silu(acc).to(torch.bfloat16)

    torch.testing.assert_close(out, ref_out, atol=1e-2, rtol=1e-2)
    # Physical rollback buffer stores exact [init[1:], mixed_qkv] with 0 error
    ref_phys = seq[1:]  # [K + 2, dim]
    torch.testing.assert_close(conv_phys[0], ref_phys, atol=0.0, rtol=0.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "has_final,verify_w,accept_len,track_step",
    [
        (False, 96, 1, -1),
        (False, 96, 45, 31),
        (False, 96, 96, -1),
        (True, 128, 63, -1),
        (True, 128, 65, 64),
        (True, 128, 128, -1),
    ],
)
def test_commit_gdn_wide_verify_rollback_and_radix_track(
    has_final: bool, verify_w: int, accept_len: int, track_step: int
):
    device = torch.device("cuda")
    torch.manual_seed(7 + verify_w + accept_len)
    L, num_slots, H, HV, Kdim, Vdim = 2, 4, 2, 4, 64, 64
    conv_dim = 256

    scratch = GDNWideVerifyScratch(
        mamba_layer_ids=list(range(L)),
        num_q_heads=H,
        num_k_heads=H,
        num_v_heads=HV,
        head_k_dim=Kdim,
        head_v_dim=Vdim,
        conv_dim=conv_dim,
        conv_state_len=3,
        conv_dtype=torch.bfloat16,
        ssm_dtype=torch.bfloat16,
        max_k=verify_w,
        device=device,
        has_final_state=has_final,
    )

    temporal = torch.randn((L, num_slots, HV, Vdim, Kdim), dtype=torch.bfloat16, device=device) * 0.1
    conv_states = torch.randn((L, num_slots, conv_dim, 3), dtype=torch.bfloat16, device=device)

    # Populate scratch k/v/alpha/beta and conv_phys
    scratch.k_buf[:, :verify_w].copy_(
        F.normalize(torch.randn((L, verify_w, H, Kdim), device=device), dim=-1).to(torch.bfloat16)
    )
    scratch.v_buf[:, :verify_w].copy_(
        torch.randn((L, verify_w, HV, Vdim), dtype=torch.bfloat16, device=device) * 0.2
    )
    scratch.alpha_buf[:, :verify_w].uniform_(0.85, 0.99)
    scratch.beta_buf[:, :verify_w].uniform_(0.05, 0.4)
    scratch.conv_phys.copy_(torch.randn_like(scratch.conv_phys))

    slot = 1
    track_slot = 3
    init_temporal = temporal[:, slot].clone()

    # Compute exact reference states per step (and fill mid/final checkpoints if enabled)
    ref_final_list = []
    ref_track_list = []
    for li in range(L):
        s = init_temporal[li].float()
        ref_final = None
        ref_track = None
        for t in range(verify_w):
            s = _delta_rule_step_ref(
                s,
                scratch.k_buf[li, t],
                scratch.v_buf[li, t],
                scratch.alpha_buf[li, t],
                scratch.beta_buf[li, t],
            )
            if has_final and scratch.has_mid_ckpt and t == 63:
                scratch.state_buf[L + li].copy_(s.to(torch.bfloat16))
            if has_final and t == verify_w - 1:
                scratch.state_buf[li].copy_(s.to(torch.bfloat16))
            if t == accept_len - 1:
                ref_final = s.to(torch.bfloat16)
            if track_step >= 0 and t == track_step:
                ref_track = s.to(torch.bfloat16)
        ref_final_list.append(ref_final)
        ref_track_list.append(ref_track)

    # Prewarm on inert slot -1 must not mutate live slots
    prewarm_gdn_wide_verify_commit(
        temporal=temporal,
        conv_states_list=[conv_states],
        scratch=scratch,
        verify_width=verify_w,
    )
    torch.testing.assert_close(temporal[:, slot], init_temporal, atol=0.0, rtol=0.0)

    commit_gdn_wide_verify(
        temporal=temporal,
        conv_states_list=[conv_states],
        scratch=scratch,
        state_batch_indices=torch.tensor([slot], dtype=torch.int64, device=device),
        accept_lens=torch.tensor([accept_len], dtype=torch.int64, device=device),
        last_correct_step_indices=torch.tensor([accept_len - 1], dtype=torch.int64, device=device),
        verify_width=verify_w,
        mamba_track_indices=(
            torch.tensor([track_slot], dtype=torch.int64, device=device)
            if track_step >= 0
            else None
        ),
        mamba_steps_to_track=(
            torch.tensor([track_step], dtype=torch.int64, device=device)
            if track_step >= 0
            else None
        ),
    )

    for li in range(L):
        got = temporal[li, slot].float()
        ref = ref_final_list[li].float()
        cos = F.cosine_similarity(got.flatten(), ref.flatten(), dim=0).item()
        assert cos > 0.9999, f"Layer {li} state cosine too low: {cos}"
        torch.testing.assert_close(
            conv_states[li, slot],
            scratch.conv_view[li, 0, accept_len - 1],
            atol=0.0,
            rtol=0.0,
        )
        if track_step >= 0:
            got_tr = temporal[li, track_slot].float()
            ref_tr = ref_track_list[li].float()
            cos_tr = F.cosine_similarity(got_tr.flatten(), ref_tr.flatten(), dim=0).item()
            assert cos_tr > 0.9999, f"Layer {li} tracked state cosine too low: {cos_tr}"
            torch.testing.assert_close(
                conv_states[li, track_slot],
                scratch.conv_view[li, 0, track_step],
                atol=0.0,
                rtol=0.0,
            )
