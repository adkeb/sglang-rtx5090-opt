"""SM120 / CUDA Triton op for DFlash2:
Fused DFlashGroupedConv finish + residual add + RMSNorm (eliminates 10 kernel
launches and HBM round-trips per draft step).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _dflash_conv_finish_add_rmsnorm_kernel(
    hidden_ptr,
    delta_ptr,
    base_ptr,
    residual_ptr,
    norm_weight_ptr,
    out_norm_ptr,
    out_residual_ptr,
    hidden_size,
    hidden_row_stride,
    delta_row_stride,
    delta_tap_stride,
    base_tap_stride,
    residual_row_stride,
    out_norm_row_stride,
    out_residual_row_stride,
    block_size,
    eps,
    TAPS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < hidden_size
    groups = cols // GROUP_SIZE
    position = row % block_size
    delta_row = delta_ptr + row * delta_row_stride + groups

    x = tl.load(hidden_ptr + row * hidden_row_stride + cols, mask=mask, other=0.0)
    coef = tl.load(base_ptr + cols, mask=mask, other=0.0).to(tl.float32) + tl.load(
        delta_row, mask=mask, other=0.0
    ).to(tl.float32)
    conv = coef * x.to(tl.float32)
    for tap in tl.static_range(1, TAPS):
        coef_t = tl.load(
            base_ptr + tap * base_tap_stride + cols, mask=mask, other=0.0
        ).to(tl.float32) + tl.load(
            delta_row + tap * delta_tap_stride, mask=mask, other=0.0
        ).to(tl.float32)
        shifted = tl.load(
            hidden_ptr + (row - tap) * hidden_row_stride + cols,
            mask=mask & (position >= tap),
            other=0.0,
        )
        conv = conv + coef_t * shifted.to(tl.float32)

    # Match BF16 rounding boundary of finish() before residual add + RMSNorm.
    conv_bf16 = conv.to(x.dtype)
    res = tl.load(residual_ptr + row * residual_row_stride + cols, mask=mask, other=0.0)
    new_res_f32 = res.to(tl.float32) + conv_bf16.to(tl.float32)
    new_res = new_res_f32.to(res.dtype)
    tl.store(out_residual_ptr + row * out_residual_row_stride + cols, new_res, mask=mask)

    # RMSNorm in fp32 over new_res (matches sglang fused_add_rmsnorm semantics)
    nr_f32 = new_res.to(tl.float32)
    mean_sq = tl.sum(nr_f32 * nr_f32, axis=0) / hidden_size
    inv_rms = tl.rsqrt(mean_sq + eps)
    w = tl.load(norm_weight_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    normed = (nr_f32 * inv_rms * w).to(x.dtype)
    tl.store(out_norm_ptr + row * out_norm_row_stride + cols, normed, mask=mask)


def dflash_conv_finish_add_rmsnorm(
    hidden_states: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    *,
    block_size: int,
    group_size: int,
    taps: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-kernel fused DFlashGroupedConv.finish + residual add + RMSNorm."""
    num_tokens, hidden_size = hidden_states.shape
    if num_tokens == 0:
        return hidden_states, residual
    assert hidden_states.stride(1) == 1 and delta.stride(2) == 1
    assert base.stride(1) == 1 and residual.stride(1) == 1
    BLOCK = triton.next_power_of_2(hidden_size)
    out_norm = torch.empty_like(hidden_states)
    out_residual = torch.empty_like(residual)
    _dflash_conv_finish_add_rmsnorm_kernel[(num_tokens,)](
        hidden_states,
        delta,
        base,
        residual,
        norm_weight,
        out_norm,
        out_residual,
        hidden_size,
        hidden_states.stride(0),
        delta.stride(0),
        delta.stride(1),
        base.stride(0),
        residual.stride(0),
        out_norm.stride(0),
        out_residual.stride(0),
        block_size,
        float(eps),
        TAPS=taps,
        GROUP_SIZE=group_size,
        BLOCK=BLOCK,
        num_warps=8 if BLOCK >= 2048 else 4,
    )
    return out_norm, out_residual
