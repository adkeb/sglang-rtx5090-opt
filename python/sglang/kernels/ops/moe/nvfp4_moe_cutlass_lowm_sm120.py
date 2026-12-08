# SPDX-License-Identifier: Apache-2.0
"""SM120 Native NVFP4 (mxf4nvf4 m16n8k64) Low-M MoE for canonical FlashInfer CUTLASS weights (M = 1..8)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

HIDDEN = 2048
INTER = 512
TOP_K = 8
MAX_TOKENS = 32
_MAX_EXPERTS = 256
_MAX_ROUTES = MAX_TOKENS * TOP_K  # 256
_M1_COUNTERS = TOP_K * (INTER // 16)  # 256
# sizeof(Routing) = (1 + 256 + 256 + 256*8) * 4 = 10244 bytes; allocate 12288 bytes aligned.
_ROUTING_BYTES = 12288

_COUNTERS_CACHE: dict[int, torch.Tensor] = {}


def _get_counters(device: torch.device) -> torch.Tensor:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    buf = _COUNTERS_CACHE.get(idx)
    if buf is None:
        if torch.cuda.is_current_stream_capturing():
            return torch.zeros((_M1_COUNTERS,), dtype=torch.int32, device=device)
        buf = torch.zeros((_M1_COUNTERS,), dtype=torch.int32, device=device)
        _COUNTERS_CACHE[idx] = buf
    return buf


@cache_once
def _module() -> Module:
    mod = load_jit(
        "nvfp4_moe_cutlass_lowm_sm120",
        cuda_files=["moe/nvfp4_moe_cutlass_lowm_sm120.cuh"],
        cuda_wrappers=[
            ("run", "sglang::nvfp4_moe_cutlass_lowm::run"),
            ("run_compute", "sglang::nvfp4_moe_cutlass_lowm::run_compute"),
            ("run_sum_shared", "sglang::nvfp4_moe_cutlass_lowm::run_sum_shared"),
        ],
        extra_cuda_cflags=["-O3"],
    )
    if torch.cuda.is_available() and not torch.cuda.is_current_stream_capturing():
        _get_counters(torch.device("cuda", torch.cuda.current_device()))
    return mod


def can_use_nvfp4_moe_cutlass_lowm_sm120(
    x: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    topk_ids: torch.Tensor,
) -> bool:
    return (
        x.is_cuda
        and x.ndim == 2
        and 1 <= x.shape[0] <= MAX_TOKENS
        and x.shape[1] == HIDDEN
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and topk_ids.ndim == 2
        and topk_ids.shape == (x.shape[0], TOP_K)
        and w13.ndim == 3
        and w13.shape[0] <= _MAX_EXPERTS
        and w13.shape[1] == 2 * INTER
        and w13.shape[2] == HIDDEN // 2
        and w2.ndim == 3
        and w2.shape[1] == HIDDEN
        and w2.shape[2] == INTER // 2
    )


def nvfp4_moe_cutlass_lowm_sm120(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    s13: torch.Tensor,
    a1_inv: torch.Tensor,
    g1_alphas: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    a2_inv: torch.Tensor,
    g2_alphas: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Routed-expert sum [M, 2048] BF16 for M <= 8 tokens on canonical CUTLASS NVFP4 weights."""
    tokens = x.shape[0]
    if topk_ids.dtype != torch.int32:
        topk_ids = topk_ids.to(torch.int32)
    if topk_weights.dtype != torch.float32:
        topk_weights = topk_weights.to(torch.float32)
    z = torch.empty((_MAX_ROUTES * (INTER // 8),), dtype=torch.int32, device=x.device)
    zs = torch.empty((_MAX_ROUTES * (INTER // 16),), dtype=torch.uint8, device=x.device)
    routed = torch.empty((_MAX_ROUTES, HIDDEN), dtype=torch.bfloat16, device=x.device)
    routing_buf = torch.empty((_ROUTING_BYTES,), dtype=torch.uint8, device=x.device)
    counters = _get_counters(x.device)
    if out is None:
        out = torch.empty_like(x)
    w13_u8 = w13.view(torch.uint8)
    w2_u8 = w2.view(torch.uint8)
    _module().run(
        x,
        topk_ids,
        topk_weights,
        w13_u8,
        s13.view(torch.uint8).reshape(-1),
        a1_inv.view(-1),
        g1_alphas.view(-1),
        w2_u8,
        s2.view(torch.uint8).reshape(-1),
        a2_inv.view(-1),
        g2_alphas.view(-1),
        z,
        zs,
        routed,
        routing_buf,
        counters,
        out,
        tokens * TOP_K,
    )
    return out


def nvfp4_moe_cutlass_lowm_compute_sm120(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    s13: torch.Tensor,
    a1_inv: torch.Tensor,
    g1_alphas: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    a2_inv: torch.Tensor,
    g2_alphas: torch.Tensor,
) -> torch.Tensor:
    """Run fc1 + fc2 on canonical CUTLASS NVFP4 weights (returns `routed` for sum_shared)."""
    tokens = x.shape[0]
    if topk_ids.dtype != torch.int32:
        topk_ids = topk_ids.to(torch.int32)
    if topk_weights.dtype != torch.float32:
        topk_weights = topk_weights.to(torch.float32)
    z = torch.empty((_MAX_ROUTES * (INTER // 8),), dtype=torch.int32, device=x.device)
    zs = torch.empty((_MAX_ROUTES * (INTER // 16),), dtype=torch.uint8, device=x.device)
    routed = torch.empty((_MAX_ROUTES, HIDDEN), dtype=torch.bfloat16, device=x.device)
    routing_buf = torch.empty((_ROUTING_BYTES,), dtype=torch.uint8, device=x.device)
    counters = _get_counters(x.device)
    w13_u8 = w13.view(torch.uint8)
    w2_u8 = w2.view(torch.uint8)
    _module().run_compute(
        x,
        topk_ids,
        topk_weights,
        w13_u8,
        s13.view(torch.uint8).reshape(-1),
        a1_inv.view(-1),
        g1_alphas.view(-1),
        w2_u8,
        s2.view(torch.uint8).reshape(-1),
        a2_inv.view(-1),
        g2_alphas.view(-1),
        z,
        zs,
        routed,
        routing_buf,
        counters,
        tokens * TOP_K,
    )
    return routed


def nvfp4_moe_cutlass_lowm_sum_shared_sm120(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    routed: torch.Tensor,
    shared_out: torch.Tensor,
    shared_gate_w: torch.Tensor,
    num_experts: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sum routed experts + fused sigmoid(x @ shared_gate_w) * shared_out."""
    if topk_ids.dtype != torch.int32:
        topk_ids = topk_ids.to(torch.int32)
    if out is None:
        out = torch.empty_like(x)
    _module().run_sum_shared(
        x,
        topk_ids,
        routed,
        shared_out,
        shared_gate_w,
        out,
        int(num_experts),
    )
    return out
