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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-launch fused QKV split + Q/K L2-norm + FP32 alpha/beta for FlashInfer GDN prefill."""
    T = mixed_qkv.shape[0]
    device = mixed_qkv.device
    dtype = mixed_qkv.dtype
    q_out = torch.empty((T, num_q_heads, head_dim), dtype=dtype, device=device)
    k_out = torch.empty((T, num_k_heads, head_dim), dtype=dtype, device=device)
    v_out = torch.empty((T, num_v_heads, head_dim), dtype=dtype, device=device)
    alpha_out = torch.empty((T, num_v_heads), dtype=torch.float32, device=device)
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
