# SPDX-License-Identifier: Apache-2.0
"""SM120 sparse GQA prefill for 16 query heads, 2 KV heads, and head_dim 256."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_HEADS = 16
_KV_HEADS = 2
_HEAD_DIM = 256
# Match Triton's BLOCK_N=16 regime (>512 total query rows on non-H20 GPUs).
_MIN_PREFILL_ROWS = 513
_MAX_SEQLEN = 1 << 20
_MAX_BATCH = 65535 // _KV_HEADS

# Measured on SM120 (RTX 5090): 8 single-warp CTAs/SM with 2-stage cp.async
# prefetch (6 KB smem/warp, 48 KB/SM leaving 80 KB L1) beats AHEAD=0 by 1.21x-1.29x
# on both 2K and 4K sparse prefix chunks.
_MIN_BLOCKS = 8
_AHEAD = 2
_CACHE_L1 = True
_WARPS = 1


@cache_once
def _jit_sparse_gqa_prefill_sm120_module() -> Module:
    l1 = "true" if _CACHE_L1 else "false"
    return load_jit(
        "sparse_gqa_prefill_sm120",
        f"{_MIN_BLOCKS}_{_AHEAD}_{l1}_{_WARPS}_paged",
        cuda_files=["attention/sparse_gqa_prefill_sm120.cuh"],
        cuda_wrappers=[
            (
                "run",
                f"sglang::sparse_gqa_prefill_sm120::run<{_MIN_BLOCKS}, {_AHEAD}, {l1}, {_WARPS}>",
            ),
            (
                "run_paged",
                f"sglang::sparse_gqa_prefill_sm120::run_paged<{_MIN_BLOCKS}, {_AHEAD}, {l1}, {_WARPS}>",
            ),
        ],
    )


def _is_bf16_heads(tensor: torch.Tensor, heads: int) -> bool:
    return (
        tensor.ndim == 3
        and tensor.shape[1:] == (heads, _HEAD_DIM)
        and tensor.dtype == torch.bfloat16
        and tensor.is_contiguous()
    )


def can_use_sparse_gqa_prefill_sm120(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    max_seqlen_k: int,
    indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
) -> bool:
    """Return whether the SM120 sparse GQA prefill kernel supports these operands."""
    if not (
        q.is_cuda
        and current_arch().is_sm(12, 0)
        and not torch.compiler.is_compiling()
        and _is_bf16_heads(q, _HEADS)
        and _is_bf16_heads(k, _KV_HEADS)
        and _is_bf16_heads(v, _KV_HEADS)
    ):
        return False
    rows = q.shape[0]
    sequences = cu_seqlens.numel() - 1
    return (
        rows >= _MIN_PREFILL_ROWS
        and 0 < max_seqlen_k <= _MAX_SEQLEN
        and 0 < sequences <= _MAX_BATCH
        and k.shape[0] == rows
        and v.shape[0] == rows
        and indices.ndim == 2
        and indices.shape[0] == rows
        and 1 <= indices.shape[1] <= (1 << 31) - 1
        and indices.dtype == torch.int32
        and indices.is_contiguous()
        and cu_seqlens.ndim == 1
        and cu_seqlens.dtype == torch.int64
        and cu_seqlens.is_contiguous()
        and k.data_ptr() % 16 == 0
        and v.data_ptr() % 16 == 0
        and q.data_ptr() % 4 == 0
        and indices.data_ptr() % 4 == 0
        and cu_seqlens.data_ptr() % 8 == 0
        and k.device == v.device == indices.device == cu_seqlens.device == q.device
    )


def sparse_gqa_prefill_sm120(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    max_seqlen_k: int,
    indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Bit-identical SM120 drop-in for ``sparse_gqa_fwd_interface_triton`` on fresh prefills."""
    out = torch.empty_like(q)
    _jit_sparse_gqa_prefill_sm120_module().run(
        q, k, v, out, indices, cu_seqlens, float(scale), int(max_seqlen_k)
    )
    return out


def can_use_sparse_gqa_paged_prefill_sm120(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    indices: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    kv_lens: torch.Tensor,
    req_to_token: torch.Tensor,
    req_indices: torch.Tensor,
    max_q: int,
) -> bool:
    """Return whether the direct-paged SM120 BF16 sparse prefill kernel supports these operands."""
    if not (
        q.is_cuda
        and current_arch().is_sm(12, 0)
        and not torch.compiler.is_compiling()
        and _is_bf16_heads(q, _HEADS)
        and _is_bf16_heads(k_cache, _KV_HEADS)
        and _is_bf16_heads(v_cache, _KV_HEADS)
    ):
        return False
    rows = q.shape[0]
    sequences = cu_seqlens_q.numel() - 1
    return (
        rows >= _MIN_PREFILL_ROWS
        and 0 < max_q <= _MAX_SEQLEN
        and 0 < sequences <= _MAX_BATCH
        and k_cache.shape[0] == v_cache.shape[0]
        and k_cache.shape[0] > 0
        and indices.ndim == 2
        and indices.shape[0] == rows
        and 1 <= indices.shape[1] <= (1 << 31) - 1
        and indices.dtype == torch.int32
        and indices.is_contiguous()
        and cu_seqlens_q.ndim == 1
        and cu_seqlens_q.dtype == torch.int64
        and cu_seqlens_q.is_contiguous()
        and kv_lens.ndim == 1
        and kv_lens.numel() >= sequences
        and kv_lens.dtype == torch.int32
        and kv_lens.is_contiguous()
        and req_to_token.ndim == 2
        and req_to_token.dtype == torch.int32
        and req_to_token.is_contiguous()
        and req_indices.ndim == 1
        and req_indices.numel() >= sequences
        and req_indices.dtype == torch.int32
        and req_indices.is_contiguous()
        and k_cache.data_ptr() % 16 == 0
        and v_cache.data_ptr() % 16 == 0
        and q.data_ptr() % 4 == 0
        and indices.data_ptr() % 4 == 0
        and cu_seqlens_q.data_ptr() % 8 == 0
        and k_cache.device == v_cache.device == indices.device == cu_seqlens_q.device == q.device
        and kv_lens.device == req_to_token.device == req_indices.device == q.device
    )


def sparse_gqa_paged_prefill_sm120(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    indices: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    kv_lens: torch.Tensor,
    req_to_token: torch.Tensor,
    req_indices: torch.Tensor,
    scale: float,
    max_q: int,
) -> torch.Tensor:
    """Direct-paged SM120 BF16 sparse prefill reading K/V cache without pack_qsa_prefill_kv."""
    out = torch.empty_like(q)
    _jit_sparse_gqa_prefill_sm120_module().run_paged(
        q,
        k_cache,
        v_cache,
        out,
        indices,
        cu_seqlens_q,
        kv_lens,
        req_to_token,
        req_indices,
        float(scale),
        int(max_q),
    )
    return out
