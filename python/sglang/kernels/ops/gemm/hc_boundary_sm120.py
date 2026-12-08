# SPDX-License-Identifier: Apache-2.0
"""Wave-3 SM120 fused gated hyper-connection boundary (ALL M >= 1: zero-atomic decode + fused TC prefill)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch
import torch.nn.functional as F

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.gemm.hc_mix_sm120 import _aligned_bf16

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_STREAMS = 4
_HIDDEN = 2048
_WIDTH = _STREAMS * _HIDDEN
_RANK = 256
_MAX_DECODE_ROWS = 24
_FUSED_UP_GEMM_MIN_ROWS = 128


def can_use_hc_boundary_sm120(
    hyper_input: torch.Tensor,
    down: torch.Tensor,
    up: torch.Tensor,
    hc_count: int,
    hidden_size: int,
    norm_weight: Optional[torch.Tensor] = None,
) -> bool:
    """Return whether SM120 fused HC boundary supports these operands (ALL M >= 1)."""
    if not (
        hyper_input.is_cuda
        and current_arch().is_sm(12, 0)
        and not torch.compiler.is_compiling()
        and hc_count == _STREAMS
        and hidden_size == _HIDDEN
        and hyper_input.ndim == 2
        and hyper_input.shape[0] >= 1
    ):
        return False
    rows = hyper_input.shape[0]
    if not (
        hyper_input.device == down.device == up.device
        and _aligned_bf16(hyper_input, (rows, _WIDTH))
        and _aligned_bf16(down, (_RANK, _WIDTH))
        and _aligned_bf16(up, (_WIDTH, _RANK))
    ):
        return False
    if norm_weight is not None and not (
        norm_weight.device == hyper_input.device
        and _aligned_bf16(norm_weight, (_WIDTH,))
    ):
        return False
    return True


@cache_once
def _module() -> Module:
    return load_jit(
        "hc_boundary_sm120",
        cuda_files=["gemm/hc_boundary_sm120.cuh"],
        cuda_wrappers=[
            ("hc_boundary", "sglang::hc_boundary_sm120::hc_boundary"),
            ("hc_boundary_apply", "sglang::hc_boundary_sm120::hc_boundary_apply"),
            (
                "hc_prefill_combine_norm_gate",
                "sglang::hc_boundary_sm120::hc_prefill_combine_norm_gate",
            ),
            (
                "hc_prefill_up_mix_gemm",
                "sglang::hc_boundary_sm120::hc_prefill_up_mix_gemm",
            ),
            (
                "hc_prefill_up_mix_reduce",
                "sglang::hc_boundary_sm120::hc_prefill_up_mix_reduce",
            ),
        ],
    )


def hc_boundary_sm120(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    down: torch.Tensor,
    up: torch.Tensor,
    inject: Optional[torch.Tensor],
    eps: float,
    combine: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    x_out: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Return (mixed [M, 2048], hyper_input [M, 8192], normed, gate [M, 4] fp32)."""
    rows = x.shape[0]
    normed = torch.empty_like(x)
    mixed = x.new_empty((rows, _HIDDEN))
    gate = (
        torch.empty((rows, _STREAMS), dtype=torch.float32, device=x.device)
        if inject is not None
        else None
    )
    if combine is not None:
        y, gate_in = combine
        if x_out is None:
            x_out = torch.empty_like(x)
    else:
        y, gate_in, x_out = x, x, x

    if rows > _MAX_DECODE_ROWS:
        mod = _module()
        mod.hc_prefill_combine_norm_gate(
            x,
            y,
            gate_in,
            x_out,
            norm_weight,
            inject if inject is not None else down,
            normed,
            gate if gate is not None else normed,
            float(eps),
            int(combine is not None),
            int(inject is not None),
        )
        t = F.linear(normed, down)
        t.mul_(1.0 / _STREAMS)
        F.silu(t, inplace=True)
        if rows >= _FUSED_UP_GEMM_MIN_ROWS:
            mod.hc_prefill_up_mix_gemm(t, up, normed, mixed)
        else:
            up_out = F.linear(t, up)
            mod.hc_prefill_up_mix_reduce(up_out, normed, mixed)
        return mixed, x_out, normed, gate

    t = x.new_empty((rows, _RANK))
    _module().hc_boundary(
        x,
        y,
        gate_in,
        x_out,
        norm_weight,
        down,
        up,
        inject if inject is not None else down,
        normed,
        t,
        gate if gate is not None else normed,
        mixed,
        float(eps),
        int(combine is not None),
        int(inject is not None),
    )
    return mixed, x_out, normed, gate


def hc_boundary_apply_sm120(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    gate: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if out is None:
        out = torch.empty_like(residual)
    _module().hc_boundary_apply(block_output, residual, gate, out)
    return out
