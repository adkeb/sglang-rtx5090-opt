"""SM120 / CUDA Triton ops for DFlash2:
1. Fused DFlashGroupedConv finish + residual add + RMSNorm (eliminates 10 kernel
   launches and HBM round-trips per draft step).
2. Zero-sync GPU-resident Lossless Suffix / Prompt-Lookup Hybrid Drafter
   (strictly greedy-only, 100% bit-exact target verification parity).
"""

from __future__ import annotations

import logging
from typing import Sequence

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. Fused DFlashGroupedConv finish + residual add + RMSNorm
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# 2. Zero-Sync GPU-Resident Lossless Suffix / Prompt-Lookup Hybrid Drafter
# ---------------------------------------------------------------------------
@triton.jit
def _suffix_append_commit_kernel(
    hist_ptr,
    hist_len_ptr,
    seeded_only_ptr,
    req_pool_indices_ptr,
    anchor_tokens_ptr,
    out_tokens_ptr,
    commit_lens_ptr,
    hist_stride,
    anchor_stride,
    out_tokens_stride,
    max_hist_len: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.load(req_pool_indices_ptr + row).to(tl.int64)
    cur_len = tl.load(hist_len_ptr + slot).to(tl.int64)
    is_first = tl.load(seeded_only_ptr + slot)
    clen = tl.load(commit_lens_ptr + row).to(tl.int64)

    # On step 1 right after prefill, anchor (bonus_0) is not yet in hist: write it first.
    if is_first != 0:
        if cur_len < max_hist_len:
            anchor = tl.load(anchor_tokens_ptr + row * anchor_stride).to(tl.int32)
            tl.store(hist_ptr + slot * hist_stride + cur_len, anchor)
        cur_len = cur_len + 1

    cols = tl.arange(0, BLOCK_SIZE)
    valid = cols < clen
    toks = tl.load(out_tokens_ptr + row * out_tokens_stride + cols, mask=valid, other=0).to(tl.int32)
    dst_pos = cur_len + cols
    in_bounds = valid & (dst_pos < max_hist_len)
    tl.store(hist_ptr + slot * hist_stride + dst_pos, toks, mask=in_bounds)
    new_len = cur_len + clen
    if new_len <= max_hist_len:
        tl.store(hist_len_ptr + slot, new_len.to(tl.int32))
    else:
        tl.store(hist_len_ptr + slot, max_hist_len)
    tl.store(seeded_only_ptr + slot, 0)


@triton.jit
def _suffix_match_override_kernel(
    hist_ptr,
    hist_len_ptr,
    seeded_only_ptr,
    req_pool_indices_ptr,
    draft_tokens_ptr,
    match_len_out_ptr,
    hist_stride,
    draft_stride,
    block_size: tl.constexpr,
    max_hist_len: tl.constexpr,
    MIN_NGRAM: tl.constexpr,
    TILE: tl.constexpr,
):
    """For each request in the batch, search its GPU token history for the most
    recent exact suffix match ending at the live anchor `draft_tokens[row, 0]`.

    Priority: exact 5-gram match > exact 4-gram match (and within the same
    n-gram order, the MOST RECENT position in the history that has at least
    (block_size - 1) continuation tokens).

    When found, overwrites `draft_tokens[row, 1:block_size]` in-place.
    100% lossless because target verification checks all draft tokens identically.
    """
    row = tl.program_id(0)
    slot = tl.load(req_pool_indices_ptr + row).to(tl.int64)
    hlen = tl.load(hist_len_ptr + slot).to(tl.int32)
    is_first = tl.load(seeded_only_ptr + slot)
    anchor = tl.load(draft_tokens_ptr + row * draft_stride).to(tl.int32)

    if hlen < 8:
        tl.store(match_len_out_ptr + row, 0)
        return

    row_hist = hist_ptr + slot * hist_stride
    # On step 1 right after prefill (seeded_only=1), anchor is not yet in hist -> end_idx = hlen.
    # After any decode commit (seeded_only=0), bonus==anchor is at hist[hlen-1] -> end_idx = hlen - 1.
    end_idx = tl.where(is_first != 0, hlen, hlen - 1)

    if end_idx < 6:
        tl.store(match_len_out_ptr + row, 0)
        return

    t0 = anchor
    t1 = tl.load(row_hist + (end_idx - 1))
    t2 = tl.load(row_hist + (end_idx - 2))
    t3 = tl.load(row_hist + (end_idx - 3))
    t4 = tl.load(row_hist + (end_idx - 4))

    # Candidate match end position `p` must satisfy:
    #   4 <= p <= end_idx - block_size   (so p+1 .. p+block_size-1 are valid past tokens!)
    search_limit = end_idx - (block_size - 1)
    if search_limit <= 4:
        tl.store(match_len_out_ptr + row, 0)
        return

    best_p5 = tl.full((), -1, tl.int32)
    best_p4 = tl.full((), -1, tl.int32)

    # Parallel scan in tiles of TILE (1024); 16K tokens = 16 iterations (~4 us!)
    offs = tl.arange(0, TILE)
    num_tiles = tl.cdiv(search_limit, TILE)
    for tile_idx in range(num_tiles):
        p = tile_idx * TILE + offs
        valid = (p >= 4) & (p < search_limit)
        v0 = tl.load(row_hist + p, mask=valid, other=-2)
        m0 = valid & (v0 == t0)
        # Fast skip when no t0 hit in this tile
        v1 = tl.load(row_hist + p - 1, mask=m0, other=-2)
        m1 = m0 & (v1 == t1)
        v2 = tl.load(row_hist + p - 2, mask=m1, other=-2)
        m2 = m1 & (v2 == t2)
        v3 = tl.load(row_hist + p - 3, mask=m2, other=-2)
        m4 = m2 & (v3 == t3)
        v4 = tl.load(row_hist + p - 4, mask=m4, other=-2)
        m5 = m4 & (v4 == t4)

        cand4 = tl.max(tl.where(m4, p, -1), axis=0)
        cand5 = tl.max(tl.where(m5, p, -1), axis=0)
        best_p4 = tl.maximum(best_p4, cand4)
        best_p5 = tl.maximum(best_p5, cand5)

    best_p = tl.where(best_p5 >= 0, best_p5, best_p4)
    if best_p >= 0:
        for k in tl.static_range(1, block_size):
            tok = tl.load(row_hist + best_p + k).to(tl.int64)
            tl.store(draft_tokens_ptr + row * draft_stride + k, tok)
        tl.store(match_len_out_ptr + row, block_size - 1)
    else:
        tl.store(match_len_out_ptr + row, 0)


class DFlashSuffixHybrid:
    """Zero-sync GPU-resident lossless suffix / prompt-lookup hybrid drafter.

    Maintains a compact GPU token history ring per active request pool slot
    (`max_slots * 16384 * 4B` ~ 2 MB for 32 slots). On greedy decode steps,
    if the live trailing 4-gram/5-gram matches an earlier span in the prompt or
    generated output, overrides `draft_tokens[:, 1:]` with exact continuation
    tokens in ~5 us on GPU with zero CPU-GPU sync.
    """

    def __init__(
        self,
        *,
        max_slots: int,
        block_size: int,
        device: torch.device,
        max_hist_len: int = 16384,
    ):
        self.max_slots = int(max_slots)
        self.block_size = int(block_size)
        self.device = device
        self.max_hist_len = int(max_hist_len)
        self.hist = torch.full(
            (self.max_slots, self.max_hist_len),
            -1,
            dtype=torch.int32,
            device=device,
        )
        self.hist_len = torch.zeros(
            (self.max_slots,), dtype=torch.int32, device=device
        )
        self.seeded_only = torch.zeros(
            (self.max_slots,), dtype=torch.int32, device=device
        )
        # Track last seeded rid per slot so chunked prefills only seed once.
        self._slot_rid: list[object] = [None] * self.max_slots
        self._match_len_buf = torch.zeros(
            (self.max_slots,), dtype=torch.int32, device=device
        )

    def seed_prefill(
        self,
        req_pool_indices: torch.Tensor,
        reqs: Sequence,
    ) -> None:
        """Asynchronously populate prompt token history on prefill."""
        if not reqs:
            return
        for i, req in enumerate(reqs):
            kv = getattr(req, "kv", None)
            slot_val = getattr(kv, "req_pool_idx", None) if kv is not None else getattr(req, "req_pool_idx", None)
            if slot_val is None:
                slot_val = int(req_pool_indices[i].item())
            slot = int(slot_val)
            if slot < 0 or slot >= self.max_slots:
                continue
            rid = getattr(req, "rid", id(req))
            if self._slot_rid[slot] == rid:
                continue
            self._slot_rid[slot] = rid
            ids = getattr(req, "origin_input_ids", None)
            if not ids:
                self.hist_len[slot] = 0
                continue
            # Keep the tail up to max_hist_len - 1024 so decode commits still fit.
            cap = self.max_hist_len - 1024
            if len(ids) > cap:
                ids = ids[-cap:]
            n = len(ids)
            t64 = torch.tensor(ids, dtype=torch.int64)
            t = torch.where((t64 >= 0) & (t64 < 1000000), t64, -3).to(torch.int32).pin_memory()
            self.hist[slot, :n].copy_(t, non_blocking=True)
            self.hist_len[slot].fill_(n)
            self.seeded_only[slot].fill_(1)

    def commit_decode(
        self,
        *,
        req_pool_indices: torch.Tensor,
        anchor_tokens: torch.Tensor,
        out_tokens: torch.Tensor,
        commit_lens: torch.Tensor,
    ) -> None:
        """Append accepted decode tokens to GPU history (zero sync, ~2 us)."""
        bs = int(commit_lens.shape[0])
        if bs == 0:
            return
        _suffix_append_commit_kernel[(bs,)](
            self.hist,
            self.hist_len,
            self.seeded_only,
            req_pool_indices,
            anchor_tokens,
            out_tokens,
            commit_lens,
            self.hist.stride(0),
            anchor_tokens.stride(0),
            out_tokens.stride(0),
            max_hist_len=self.max_hist_len,
            BLOCK_SIZE=triton.next_power_of_2(self.block_size),
            num_warps=1,
        )

    def match_and_override(
        self,
        *,
        req_pool_indices: torch.Tensor,
        draft_tokens: torch.Tensor,
    ) -> torch.Tensor:
        """Search GPU history and override draft_tokens[:, 1:] on exact 4/5-gram hits."""
        bs = int(draft_tokens.shape[0])
        if bs == 0:
            return self._match_len_buf[:0]
        out_match = self._match_len_buf[:bs]
        _suffix_match_override_kernel[(bs,)](
            self.hist,
            self.hist_len,
            self.seeded_only,
            req_pool_indices,
            draft_tokens,
            out_match,
            self.hist.stride(0),
            draft_tokens.stride(0),
            block_size=self.block_size,
            max_hist_len=self.max_hist_len,
            MIN_NGRAM=4,
            TILE=1024,
            num_warps=8,
        )
        return out_match
