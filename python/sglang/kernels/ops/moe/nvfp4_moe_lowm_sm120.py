# SPDX-License-Identifier: Apache-2.0
"""SM120 routed NVFP4 MoE for 1..8 tokens on Marlin-repacked experts (W4A16).

Wave-2 adds:
- M=1 Split-K 512-CTA fast path (gate_up_m1_splitk + down_m1_splitk)
- M=2..8 high-occupancy kBatch=2, kDownWarps=2 down_kernel
- Split compute + fused shared_gate_sigmoid_mul_add sum entrypoints for zero-clone PDL overlap
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

HIDDEN = 2048
INTER = 512
TOP_K = 8
MAX_TOKENS = 8
_MAX_ROUTES = MAX_TOKENS * TOP_K
_M1_COUNTERS = TOP_K * (INTER // 64)  # 64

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
        "nvfp4_moe_lowm_sm120",
        cuda_files=["moe/nvfp4_moe_lowm_sm120.cuh"],
        cuda_wrappers=[
            ("run", "sglang::nvfp4_moe_lowm::run"),
            ("run_compute", "sglang::nvfp4_moe_lowm::run_compute"),
            ("run_sum_shared", "sglang::nvfp4_moe_lowm::run_sum_shared"),
        ],
    )
    if torch.cuda.is_available() and not torch.cuda.is_current_stream_capturing():
        _get_counters(torch.device("cuda", torch.cuda.current_device()))
    return mod


def nvfp4_moe_lowm_sm120(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    s13: torch.Tensor,
    g13: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    g2: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Routed-expert sum [M, 2048] BF16 for M <= 8 tokens."""
    tokens = x.shape[0]
    act = torch.empty((_MAX_ROUTES, INTER), dtype=torch.bfloat16, device=x.device)
    routed = torch.empty((_MAX_ROUTES, HIDDEN), dtype=torch.bfloat16, device=x.device)
    counters = _get_counters(x.device)
    if out is None:
        out = torch.empty_like(x)
    _module().run(
        x,
        topk_ids,
        topk_weights,
        w13,
        s13.view(torch.uint8),
        g13,
        w2,
        s2.view(torch.uint8),
        g2,
        act,
        routed,
        counters,
        out,
        min(tokens * TOP_K, w13.shape[0]),
    )
    return out


def nvfp4_moe_lowm_compute_sm120(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    s13: torch.Tensor,
    g13: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    g2: torch.Tensor,
) -> torch.Tensor:
    """Run gate_up + down (returns `routed` scratch for nvfp4_moe_lowm_sum_shared_sm120)."""
    tokens = x.shape[0]
    act = torch.empty((_MAX_ROUTES, INTER), dtype=torch.bfloat16, device=x.device)
    routed = torch.empty((_MAX_ROUTES, HIDDEN), dtype=torch.bfloat16, device=x.device)
    counters = _get_counters(x.device)
    _module().run_compute(
        x,
        topk_ids,
        topk_weights,
        w13,
        s13.view(torch.uint8),
        g13,
        w2,
        s2.view(torch.uint8),
        g2,
        act,
        routed,
        counters,
        min(tokens * TOP_K, w13.shape[0]),
    )
    return routed


def nvfp4_moe_lowm_sum_shared_sm120(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    g2: torch.Tensor,
    routed: torch.Tensor,
    shared_out: torch.Tensor,
    shared_gate_w: torch.Tensor,
    num_experts: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sum routed experts + fused sigmoid(x @ shared_gate_w) * shared_out."""
    if out is None:
        out = torch.empty_like(x)
    _module().run_sum_shared(
        x,
        topk_ids,
        topk_weights,
        g2,
        routed,
        shared_out,
        shared_gate_w,
        out,
        int(num_experts),
    )
    return out
