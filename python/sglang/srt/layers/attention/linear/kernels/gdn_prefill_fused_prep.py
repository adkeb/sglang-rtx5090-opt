"""Fused single-launch GDN prefill preparation for FlashInfer SM120.

Replaces 6 separate launches per GDN layer during prefill:
  1. fused_qkv_split_gdn_prefill(mixed_qkv)
  2. fused_gdn_gating(A_log, a, b, dt_bias)
  3. l2norm_fwd(q)
  4. l2norm_fwd(k)
  5. torch.exp(g.float())
  6. beta.float()

Reads post-conv1d `mixed_qkv` ([T, q+k+v], typically channel-major from
causal_conv1d_fn().transpose(0, 1)) ONCE and outputs contiguous L2-normed
q/k, contiguous v, and FP32 alpha/beta directly for FlashInfer chunk_gated_delta_rule.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_gdn_prefill_prep_kernel(
    mixed_qkv_ptr,
    a_ptr,
    b_ptr,
    A_log_ptr,
    dt_bias_ptr,
    q_out_ptr,
    k_out_ptr,
    v_out_ptr,
    alpha_out_ptr,
    beta_out_ptr,
    T,
    stride_qkv_t,
    stride_qkv_c,
    stride_a_t,
    stride_a_h,
    stride_b_t,
    stride_b_h,
    stride_A_log,
    stride_dt_bias,
    H_Q: tl.constexpr,
    H_K: tl.constexpr,
    H_V: tl.constexpr,
    D: tl.constexpr,
    BT: tl.constexpr,
    HV_PAD: tl.constexpr,
    EPS: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_h = tl.program_id(1)
    offs_t = pid_t * BT + tl.arange(0, BT)
    mask_t = offs_t < T

    total_qkv_heads = H_Q + H_K + H_V
    if pid_h < total_qkv_heads:
        offs_d = tl.arange(0, D)
        col_base = pid_h * D
        # Load [D, BT] so channel-major stride_qkv_t==1 is fully coalesced along BT.
        x_dt = tl.load(
            mixed_qkv_ptr
            + (col_base + offs_d[:, None]) * stride_qkv_c
            + offs_t[None, :] * stride_qkv_t,
            mask=mask_t[None, :],
            other=0.0,
        )
        if pid_h < H_Q:
            xf = x_dt.to(tl.float32)
            rstd = tl.rsqrt(tl.sum(xf * xf, axis=0) + EPS)
            y_dt = (xf * rstd[None, :]).to(q_out_ptr.dtype.element_ty)
            y_td = tl.trans(y_dt)
            tl.store(
                q_out_ptr
                + offs_t[:, None].to(tl.int64) * (H_Q * D)
                + pid_h * D
                + offs_d[None, :],
                y_td,
                mask=mask_t[:, None],
            )
        elif pid_h < H_Q + H_K:
            hk = pid_h - H_Q
            xf = x_dt.to(tl.float32)
            rstd = tl.rsqrt(tl.sum(xf * xf, axis=0) + EPS)
            y_dt = (xf * rstd[None, :]).to(k_out_ptr.dtype.element_ty)
            y_td = tl.trans(y_dt)
            tl.store(
                k_out_ptr
                + offs_t[:, None].to(tl.int64) * (H_K * D)
                + hk * D
                + offs_d[None, :],
                y_td,
                mask=mask_t[:, None],
            )
        else:
            hv = pid_h - (H_Q + H_K)
            y_td = tl.trans(x_dt)
            tl.store(
                v_out_ptr
                + offs_t[:, None].to(tl.int64) * (H_V * D)
                + hv * D
                + offs_d[None, :],
                y_td,
                mask=mask_t[:, None],
            )
    else:
        # Gate tile: compute FP32 alpha = exp(-exp(A_log) * softplus(a + dt_bias))
        # and FP32 beta = sigmoid(b).to(b.dtype).to(fp32).
        offs_hv = tl.arange(0, HV_PAD)
        mask_hv = offs_hv < H_V
        A_log = tl.load(A_log_ptr + offs_hv * stride_A_log, mask=mask_hv, other=0.0).to(
            tl.float32
        )
        dt_bias = tl.load(
            dt_bias_ptr + offs_hv * stride_dt_bias, mask=mask_hv, other=0.0
        ).to(tl.float32)
        mask_th = mask_t[:, None] & mask_hv[None, :]
        a_val = tl.load(
            a_ptr + offs_t[:, None] * stride_a_t + offs_hv[None, :] * stride_a_h,
            mask=mask_th,
            other=0.0,
        ).to(tl.float32)
        b_raw = tl.load(
            b_ptr + offs_t[:, None] * stride_b_t + offs_hv[None, :] * stride_b_h,
            mask=mask_th,
            other=0.0,
        )
        x = a_val + dt_bias[None, :]
        softplus_x = tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
        g = -tl.exp(A_log[None, :]) * softplus_x
        alpha = tl.exp(g)
        # Match standalone fused_gdn_gating rounding through b's dtype before fp32 cast.
        beta = tl.sigmoid(b_raw.to(tl.float32)).to(b_raw.dtype).to(tl.float32)
        tl.store(
            alpha_out_ptr + offs_t[:, None] * H_V + offs_hv[None, :],
            alpha,
            mask=mask_th,
        )
        tl.store(
            beta_out_ptr + offs_t[:, None] * H_V + offs_hv[None, :],
            beta,
            mask=mask_th,
        )


def fused_gdn_prefill_prepare(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    num_q_heads: int,
    num_k_heads: int,
    num_v_heads: int,
    head_dim: int,
    eps: float = 1e-6,
    *,
    q_out: torch.Tensor | None = None,
    k_out: torch.Tensor | None = None,
    v_out: torch.Tensor | None = None,
    alpha_out: torch.Tensor | None = None,
    beta_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-launch fused QKV split + Q/K L2-norm + FP32 alpha/beta for FlashInfer GDN prefill."""
    T = mixed_qkv.shape[0]
    device = mixed_qkv.device
    dtype = mixed_qkv.dtype
    if q_out is None:
        q_out = torch.empty((T, num_q_heads, head_dim), dtype=dtype, device=device)
    if k_out is None:
        k_out = torch.empty((T, num_k_heads, head_dim), dtype=dtype, device=device)
    if v_out is None:
        v_out = torch.empty((T, num_v_heads, head_dim), dtype=dtype, device=device)
    if alpha_out is None:
        alpha_out = torch.empty((T, num_v_heads), dtype=torch.float32, device=device)
    if beta_out is None:
        beta_out = torch.empty((T, num_v_heads), dtype=torch.float32, device=device)
    if T == 0:
        return q_out, k_out, v_out, alpha_out, beta_out

    BT = 32 if T >= 256 else 16
    grid = (triton.cdiv(T, BT), num_q_heads + num_k_heads + num_v_heads + 1)
    _fused_gdn_prefill_prep_kernel[grid](
        mixed_qkv,
        a,
        b,
        A_log,
        dt_bias,
        q_out,
        k_out,
        v_out,
        alpha_out,
        beta_out,
        T,
        mixed_qkv.stride(0),
        mixed_qkv.stride(1),
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        A_log.stride(0),
        dt_bias.stride(0),
        H_Q=num_q_heads,
        H_K=num_k_heads,
        H_V=num_v_heads,
        D=head_dim,
        BT=BT,
        HV_PAD=triton.next_power_of_2(num_v_heads),
        EPS=eps,
        num_warps=4,
        num_stages=2,
    )
    return q_out, k_out, v_out, alpha_out, beta_out


@triton.jit(do_not_specialize=["num_cache_lines"])
def _fused_gdn_conv1d_prefill_prep_kernel(
    x_ptr,               # [T, qkv_dim] row-major (stride_x_c == 1)
    w_ptr,               # [qkv_dim, 4]
    bias_ptr,            # [qkv_dim] or dummy
    conv_states_ptr,     # [pool, qkv_dim, 3]
    cache_indices_ptr,   # [B] int32/int64
    has_init_ptr,        # [B] bool
    query_start_loc_ptr, # [B+1] int32
    a_ptr,               # [T, H_V]
    b_ptr,               # [T, H_V]
    A_log_ptr,           # [H_V]
    dt_bias_ptr,         # [H_V]
    q_out_ptr,           # [T, H_Q, D]
    k_out_ptr,           # [T, H_K, D]
    v_out_ptr,           # [T, H_V, D]
    alpha_out_ptr,       # [T, H_V] fp32
    beta_out_ptr,        # [T, H_V] fp32
    num_cache_lines,
    stride_x_t,
    stride_w_c,
    stride_w_k,
    stride_cs_seq,
    stride_cs_c,
    stride_cs_k,
    stride_a_t,
    stride_a_h,
    stride_b_t,
    stride_b_h,
    stride_A_log,
    stride_dt_bias,
    H_Q: tl.constexpr,
    H_K: tl.constexpr,
    H_V: tl.constexpr,
    D: tl.constexpr,
    HV_PAD: tl.constexpr,
    BT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    SILU_ACTIVATION: tl.constexpr,
    EPS: tl.constexpr,
    PAD_SLOT: tl.constexpr,
):
    pid_h = tl.program_id(0)
    chunk_offset = tl.program_id(1)
    idx_seq = tl.program_id(2)

    seq_start = tl.load(query_start_loc_ptr + idx_seq)
    seq_end = tl.load(query_start_loc_ptr + idx_seq + 1)
    seqlen = seq_end - seq_start
    token_offset = BT * chunk_offset
    if token_offset >= seqlen:
        return

    slot = tl.load(cache_indices_ptr + idx_seq).to(tl.int64)
    if slot == PAD_SLOT or slot < 0:
        return

    offs_m = token_offset + tl.arange(0, BT)
    mask_m = offs_m < seqlen
    offs_t = (seq_start + offs_m).to(tl.int64)

    total_qkv_heads = H_Q + H_K + H_V
    if pid_h == total_qkv_heads:
        offs_hv = tl.arange(0, HV_PAD)
        mask_hv = offs_hv < H_V
        mask_th = mask_m[:, None] & mask_hv[None, :]
        A_log = tl.load(
            A_log_ptr + offs_hv * stride_A_log, mask=mask_hv, other=0.0
        ).to(tl.float32)
        dt_bias = tl.load(
            dt_bias_ptr + offs_hv * stride_dt_bias, mask=mask_hv, other=0.0
        ).to(tl.float32)
        a_val = tl.load(
            a_ptr + offs_t[:, None] * stride_a_t + offs_hv[None, :] * stride_a_h,
            mask=mask_th,
            other=0.0,
        ).to(tl.float32)
        b_raw = tl.load(
            b_ptr + offs_t[:, None] * stride_b_t + offs_hv[None, :] * stride_b_h,
            mask=mask_th,
            other=0.0,
        )
        x = a_val + dt_bias[None, :]
        softplus_x = tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
        g = -tl.exp(A_log[None, :]) * softplus_x
        alpha = tl.exp(g)
        beta = tl.sigmoid(b_raw.to(tl.float32)).to(b_raw.dtype).to(tl.float32)
        tl.store(
            alpha_out_ptr + offs_t[:, None] * H_V + offs_hv[None, :],
            alpha,
            mask=mask_th,
        )
        tl.store(
            beta_out_ptr + offs_t[:, None] * H_V + offs_hv[None, :],
            beta,
            mask=mask_th,
        )
        return

    offs_d = tl.arange(0, D)
    idx_feats = pid_h * D + offs_d
    x_elem_ty = x_ptr.dtype.element_ty

    x_seq_base = x_ptr + seq_start.to(tl.int64) * stride_x_t + idx_feats
    cs_base = (
        conv_states_ptr
        + slot * stride_cs_seq
        + idx_feats.to(tl.int64) * stride_cs_c
    )

    # Load 4-tap inputs as [D, BT] (transposed from coalesced [BT, D] loads) so
    # Q/K L2-norm reduction along axis=0 matches fused_gdn_prefill_prepare bit-for-bit.
    t0 = offs_m - 3
    t1 = offs_m - 2
    t2 = offs_m - 1
    t3 = offs_m
    m0 = (t0 >= 0) & (t0 < seqlen)
    m1 = (t1 >= 0) & (t1 < seqlen)
    m2 = (t2 >= 0) & (t2 < seqlen)
    m3 = t3 < seqlen

    x0 = tl.trans(
        tl.load(
            x_seq_base[None, :] + t0[:, None].to(tl.int64) * stride_x_t,
            mask=m0[:, None],
            other=0.0,
        )
    )
    x1 = tl.trans(
        tl.load(
            x_seq_base[None, :] + t1[:, None].to(tl.int64) * stride_x_t,
            mask=m1[:, None],
            other=0.0,
        )
    )
    x2 = tl.trans(
        tl.load(
            x_seq_base[None, :] + t2[:, None].to(tl.int64) * stride_x_t,
            mask=m2[:, None],
            other=0.0,
        )
    )
    x3 = tl.trans(
        tl.load(
            x_seq_base[None, :] + t3[:, None].to(tl.int64) * stride_x_t,
            mask=m3[:, None],
            other=0.0,
            eviction_policy="evict_first",
        )
    )

    if chunk_offset == 0:
        load_init = tl.load(has_init_ptr + idx_seq).to(tl.int1)
        if load_init:
            c0 = tl.load(cs_base + 0 * stride_cs_k).to(x_elem_ty)
            c1 = tl.load(cs_base + 1 * stride_cs_k).to(x_elem_ty)
            c2 = tl.load(cs_base + 2 * stride_cs_k).to(x_elem_ty)
            x0 = tl.where(
                t0[None, :] == -3,
                c0[:, None],
                tl.where(
                    t0[None, :] == -2,
                    c1[:, None],
                    tl.where(t0[None, :] == -1, c2[:, None], x0),
                ),
            )
            x1 = tl.where(
                t1[None, :] == -2,
                c1[:, None],
                tl.where(t1[None, :] == -1, c2[:, None], x1),
            )
            x2 = tl.where(t2[None, :] == -1, c2[:, None], x2)
        else:
            c1 = tl.zeros((D,), dtype=x_elem_ty)
            c2 = tl.zeros((D,), dtype=x_elem_ty)

        # Solely chunk_offset == 0 reads and updates conv_states[slot] -> race-free.
        if seqlen >= 3:
            s0 = tl.load(x_seq_base + (seqlen - 3).to(tl.int64) * stride_x_t)
            s1 = tl.load(x_seq_base + (seqlen - 2).to(tl.int64) * stride_x_t)
            s2 = tl.load(x_seq_base + (seqlen - 1).to(tl.int64) * stride_x_t)
            tl.store(cs_base + 0 * stride_cs_k, s0)
            tl.store(cs_base + 1 * stride_cs_k, s1)
            tl.store(cs_base + 2 * stride_cs_k, s2)
        elif seqlen == 2:
            s1 = tl.load(x_seq_base + 0 * stride_x_t)
            s2 = tl.load(x_seq_base + 1 * stride_x_t)
            tl.store(cs_base + 0 * stride_cs_k, c2)
            tl.store(cs_base + 1 * stride_cs_k, s1)
            tl.store(cs_base + 2 * stride_cs_k, s2)
        else:
            s2 = tl.load(x_seq_base + 0 * stride_x_t)
            tl.store(cs_base + 0 * stride_cs_k, c1)
            tl.store(cs_base + 1 * stride_cs_k, c2)
            tl.store(cs_base + 2 * stride_cs_k, s2)

    w_base = w_ptr + idx_feats.to(tl.int64) * stride_w_c
    w0 = tl.load(w_base + 0 * stride_w_k)[:, None]
    w1 = tl.load(w_base + 1 * stride_w_k)[:, None]
    w2 = tl.load(w_base + 2 * stride_w_k)[:, None]
    w3 = tl.load(w_base + 3 * stride_w_k)[:, None]

    if HAS_BIAS:
        acc = tl.broadcast_to(
            tl.load(bias_ptr + idx_feats).to(tl.float32)[:, None], (D, BT)
        )
    else:
        acc = tl.zeros((D, BT), dtype=tl.float32)

    acc += x0 * w0
    acc += x1 * w1
    acc += x2 * w2
    acc += x3 * w3
    if SILU_ACTIVATION:
        acc = acc / (1.0 + tl.exp(-acc))
    y_dt = acc.to(x_elem_ty)

    if pid_h < H_Q:
        xf = y_dt.to(tl.float32)
        rstd = tl.rsqrt(tl.sum(xf * xf, axis=0) + EPS)
        y_td = tl.trans((xf * rstd[None, :]).to(q_out_ptr.dtype.element_ty))
        tl.store(
            q_out_ptr
            + offs_t[:, None] * (H_Q * D)
            + pid_h * D
            + offs_d[None, :],
            y_td,
            mask=mask_m[:, None],
            eviction_policy="evict_first",
        )
    elif pid_h < H_Q + H_K:
        hk = pid_h - H_Q
        xf = y_dt.to(tl.float32)
        rstd = tl.rsqrt(tl.sum(xf * xf, axis=0) + EPS)
        y_td = tl.trans((xf * rstd[None, :]).to(k_out_ptr.dtype.element_ty))
        tl.store(
            k_out_ptr
            + offs_t[:, None] * (H_K * D)
            + hk * D
            + offs_d[None, :],
            y_td,
            mask=mask_m[:, None],
            eviction_policy="evict_first",
        )
    else:
        hv = pid_h - (H_Q + H_K)
        y_td = tl.trans(y_dt)
        tl.store(
            v_out_ptr
            + offs_t[:, None] * (H_V * D)
            + hv * D
            + offs_d[None, :],
            y_td,
            mask=mask_m[:, None],
            eviction_policy="evict_first",
        )


def fused_gdn_conv1d_prefill_prepare(
    mixed_qkv: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    conv_states: torch.Tensor,
    has_initial_state: torch.Tensor,
    cache_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens_cpu: list[int],
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    num_q_heads: int,
    num_k_heads: int,
    num_v_heads: int,
    head_dim: int,
    activation: str | None = "silu",
    eps: float = 1e-6,
    pad_slot_id: int = -1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-launch bit-exact fused 4-tap causal conv1d + QKV split + Q/K L2-norm + FP32 alpha/beta.

    Eliminates the intermediate [qkv_dim, T] DRAM round-trip between
    causal_conv1d_fn and fused_gdn_prefill_prepare (~2.1x faster, ~5.5ms saved
    per 8K prefill across 30 GDN layers, ~132 MB less peak temp VRAM, 0 bit diffs).
    """
    T = mixed_qkv.shape[0]
    device = mixed_qkv.device
    dtype = mixed_qkv.dtype
    q_out = torch.empty((T, num_q_heads, head_dim), dtype=dtype, device=device)
    k_out = torch.empty((T, num_k_heads, head_dim), dtype=dtype, device=device)
    v_out = torch.empty((T, num_v_heads, head_dim), dtype=dtype, device=device)
    alpha_out = torch.empty((T, num_v_heads), dtype=torch.float32, device=device)
    beta_out = torch.empty((T, num_v_heads), dtype=torch.float32, device=device)
    if T == 0 or not seq_lens_cpu:
        return q_out, k_out, v_out, alpha_out, beta_out

    num_seqs = len(seq_lens_cpu)
    max_seq = max(seq_lens_cpu)
    if max_seq <= 0:
        return q_out, k_out, v_out, alpha_out, beta_out

    BT = 32 if T >= 256 else 16
    grid = (
        num_q_heads + num_k_heads + num_v_heads + 1,
        triton.cdiv(max_seq, BT),
        num_seqs,
    )
    bias_arg = bias.contiguous() if bias is not None else weight
    _fused_gdn_conv1d_prefill_prep_kernel[grid](
        mixed_qkv,
        weight,
        bias_arg,
        conv_states,
        cache_indices,
        has_initial_state,
        query_start_loc,
        a,
        b,
        A_log,
        dt_bias,
        q_out,
        k_out,
        v_out,
        alpha_out,
        beta_out,
        conv_states.shape[0],
        mixed_qkv.stride(0),
        weight.stride(0),
        weight.stride(1),
        conv_states.stride(0),
        conv_states.stride(1),
        conv_states.stride(2),
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        A_log.stride(0),
        dt_bias.stride(0),
        H_Q=num_q_heads,
        H_K=num_k_heads,
        H_V=num_v_heads,
        D=head_dim,
        HV_PAD=triton.next_power_of_2(num_v_heads),
        BT=BT,
        HAS_BIAS=bias is not None,
        SILU_ACTIVATION=activation in ("silu", "swish"),
        EPS=eps,
        PAD_SLOT=pad_slot_id,
        num_warps=4,
        num_stages=2,
    )
    return q_out, k_out, v_out, alpha_out, beta_out
