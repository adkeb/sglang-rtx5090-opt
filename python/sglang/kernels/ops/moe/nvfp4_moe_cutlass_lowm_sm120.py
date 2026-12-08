# SPDX-License-Identifier: Apache-2.0
"""Wave-3 Pareto-Optimal SM120 Hybrid Low-M NVFP4 MoE on canonical FlashInfer CUTLASS weights (ZERO extra VRAM):
  - M = 1 & M = 9..32: Native SM120 W4A4 (mxf4nvf4 m16n8k64, 4x FP4 Tensor Core throughput)
  - M = 2..8 (DFlash2 verify): Exact W4A16 BF16-act (m16n8k16, recovers full Marlin accept_len!)
  - M > 32 (c8/c12/prefill): AutoTuned FlashInfer CUTLASS W4A4 FP4 Tensor Cores!
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_HIDDEN = 2048
_INTER = 512
_TOPK = 8
_MAX_M = 32
_MAX_ROUTES = _MAX_M * _TOPK
_MAX_EXPERTS = 256
_M1_COUNTERS = _TOPK * (_INTER // 16)
# Routing struct size: (1 + 256 + 256 + 256*8) * 4 bytes = 10244 -> pad to 12288 bytes.
_ROUTING_BYTES = 12288

_W4A16_MAX_M = int(os.environ.get("SGLANG_SM120_CUTLASS_LOWM_W4A16_MAX_M", "8"))

_SCRATCH: dict[
    torch.device,
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
] = {}


@cache_once
def _module() -> Module:
    return load_jit(
        "nvfp4_moe_cutlass_lowm_sm120",
        cuda_files=["moe/nvfp4_moe_cutlass_lowm_sm120.cuh"],
        cuda_wrappers=[
            ("run", "sglang::nvfp4_moe_cutlass_lowm::run"),
            ("run_compute", "sglang::nvfp4_moe_cutlass_lowm::run_compute"),
            ("run_sum", "sglang::nvfp4_moe_cutlass_lowm::run_sum"),
            ("run_sum_shared", "sglang::nvfp4_moe_cutlass_lowm::run_sum_shared"),
        ],
    )


def _get_scratch(
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    buf = _SCRATCH.get(device)
    if buf is None:
        # `z` is sized [256, 512] bf16 (256 KB) so it serves BOTH W4A16 BF16 `act` (256 KB)
        # AND W4A4 packed uint32 `z` (64 KB) with ZERO extra VRAM!
        z = torch.empty((_MAX_ROUTES, _INTER), dtype=torch.bfloat16, device=device)
        zs = torch.empty((_MAX_ROUTES, _INTER // 16), dtype=torch.uint8, device=device)
        routed = torch.empty(
            (_MAX_ROUTES, _HIDDEN), dtype=torch.bfloat16, device=device
        )
        routing_buf = torch.empty((_ROUTING_BYTES,), dtype=torch.uint8, device=device)
        counters = torch.zeros((_M1_COUNTERS,), dtype=torch.int32, device=device)
        buf = (z, zs, routed, routing_buf, counters)
        _SCRATCH[device] = buf
    return buf


def _u8_view(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.uint8)


def can_use_nvfp4_moe_cutlass_lowm_sm120(
    x: torch.Tensor,
    w13_weight: torch.Tensor,
    w2_weight: torch.Tensor,
    topk_ids: torch.Tensor,
) -> bool:
    if not (
        x.is_cuda
        and current_arch().is_sm(12, 0)
        and not torch.compiler.is_compiling()
        and x.ndim == 2
        and 1 <= x.shape[0] <= _MAX_M
        and x.shape[1] == _HIDDEN
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and topk_ids.ndim == 2
        and topk_ids.shape == (x.shape[0], _TOPK)
        and topk_ids.dtype == torch.int32
        and topk_ids.is_contiguous()
    ):
        return False
    w13_u8 = _u8_view(w13_weight)
    w2_u8 = _u8_view(w2_weight)
    return (
        w13_u8.ndim == 3
        and w13_u8.shape[0] <= _MAX_EXPERTS
        and w13_u8.shape[1:] == (2 * _INTER, _HIDDEN // 2)
        and w2_u8.ndim == 3
        and w2_u8.shape[0] == w13_u8.shape[0]
        and w2_u8.shape[1:] == (_HIDDEN, _INTER // 2)
    )


def nvfp4_moe_cutlass_lowm_compute_sm120(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13_weight: torch.Tensor,
    w13_blockscale_swizzled: torch.Tensor,
    a1_inv: torch.Tensor,
    g1_alphas: torch.Tensor,
    w2_weight: torch.Tensor,
    w2_blockscale_swizzled: torch.Tensor,
    a2_inv: torch.Tensor,
    g2_alphas: torch.Tensor,
) -> torch.Tensor:
    """Run hybrid routing + fc1 + fc2 writing per-route outputs into scratch `routed`."""
    z, zs, routed, routing_buf, counters = _get_scratch(x.device)
    tokens = x.shape[0]
    w13_u8 = _u8_view(w13_weight)
    num_experts = w13_u8.shape[0]
    max_slots = min(tokens * _TOPK, num_experts + tokens - 1)
    _module().run_compute(
        x,
        topk_ids,
        topk_weights.to(torch.float32)
        if topk_weights.dtype != torch.float32
        else topk_weights,
        w13_u8,
        _u8_view(w13_blockscale_swizzled),
        a1_inv.view(-1),
        g1_alphas.view(-1),
        _u8_view(w2_weight),
        _u8_view(w2_blockscale_swizzled),
        a2_inv.view(-1),
        g2_alphas.view(-1),
        z,
        zs,
        routed,
        routing_buf,
        counters,
        max_slots,
        _W4A16_MAX_M,
    )
    return routed


def nvfp4_moe_cutlass_lowm_sum_shared_sm120(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    routed: torch.Tensor,
    shared_out: torch.Tensor,
    shared_gate_w: torch.Tensor,
    num_experts: int,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Sum routed outputs and fuse `sigmoid(x @ shared_gate_w) * shared_out`."""
    if out is None:
        out = torch.empty_like(x)
    _module().run_sum_shared(
        x,
        topk_ids,
        routed,
        shared_out,
        shared_gate_w.view(-1),
        out,
        int(num_experts),
    )
    return out


def nvfp4_moe_cutlass_lowm_sm120(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13_weight: torch.Tensor,
    w13_blockscale_swizzled: torch.Tensor,
    a1_inv: torch.Tensor,
    g1_alphas: torch.Tensor,
    w2_weight: torch.Tensor,
    w2_blockscale_swizzled: torch.Tensor,
    a2_inv: torch.Tensor,
    g2_alphas: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Full low-M MoE forward (routing + fc1 + fc2 + sum) reading CUTLASS weights."""
    z, zs, routed, routing_buf, counters = _get_scratch(x.device)
    if out is None:
        out = torch.empty_like(x)
    tokens = x.shape[0]
    w13_u8 = _u8_view(w13_weight)
    num_experts = w13_u8.shape[0]
    max_slots = min(tokens * _TOPK, num_experts + tokens - 1)
    _module().run(
        x,
        topk_ids,
        topk_weights.to(torch.float32)
        if topk_weights.dtype != torch.float32
        else topk_weights,
        w13_u8,
        _u8_view(w13_blockscale_swizzled),
        a1_inv.view(-1),
        g1_alphas.view(-1),
        _u8_view(w2_weight),
        _u8_view(w2_blockscale_swizzled),
        a2_inv.view(-1),
        g2_alphas.view(-1),
        z,
        zs,
        routed,
        routing_buf,
        counters,
        out,
        max_slots,
        _W4A16_MAX_M,
    )
    return out
