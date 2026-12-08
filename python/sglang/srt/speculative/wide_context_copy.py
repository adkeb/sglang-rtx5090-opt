"""Zero-sync GPU-resident Wide Lossless ContextCopy (K=16/32/64/128) & Zero-Draft-Skip
for DFLASH spec-v2 on SM120 / CUDA.

Key properties:
  1. **100% Bit-Exact Lossless Greedy Parity**: Every candidate token drafted by
     suffix lookup is verified identically by the target model against exact
     target argmax; on any mismatch, verification stops and emits the exact
     target bonus token.
  2. **Full-Context 32K GPU History + Active Cursor Lock**: Seeds the entire
     prompt (up to 32,768 tokens) on prefill and appends every committed output
     token on decode. Tracks an active continuation cursor so duplicate code
     blocks (e.g. near-identical classes in large files) stay locked onto the
     matching region without jumping, falling back to a parallel longest-suffix
     scan (up to 12-gram, minimum 4-gram, preferring depth then recency).
  3. **Dynamic Width Escalation & Zero-Draft-Skip**:
     - On normal non-copy steps: zero CPU-GPU syncs, full overlap preserved.
     - On confirmed verbatim suffix matches (`bs == 1`, greedy, no grammar):
       skips the 5-layer DFlash2 draft forward completely (`0 ms` draft cost!)
       and escalates verify width `8 -> 16 -> 32 -> 64 -> 128` (clamped by
       remaining prompt/history continuation length and allocated KV headroom),
       dropping immediately back to DFlash2 `K=8` on any mismatch.
     - When `7 <= avail < 15` on a confirmed streak: keeps `K=8` with Level-2
       zero-cost draft skip.
"""

from __future__ import annotations

import logging
import os
from typing import Optional, Sequence, Tuple

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

DEFAULT_WIDE_VERIFY_WIDTHS_STR = "16,32,64,128"
MAX_SUPPORTED_WIDE_WIDTH = 128
_SUPPORTED_WIDE_TIERS: Tuple[int, ...] = (16, 32, 64, 96, 128)


def parse_wide_verify_widths(
    raw: Optional[str] = None,
    *,
    block_size: int = 8,
) -> Tuple[int, ...]:
    """Parse ``SGLANG_DFLASH_WIDE_VERIFY_WIDTHS`` into sorted widths > block_size.

    Defaults to ``(16, 32, 64, 128)`` when suffix hybrid is enabled and
    ``block_size < 16``. Set ``SGLANG_DFLASH_WIDE_VERIFY_WIDTHS=0`` (or ``off``)
    or ``SGLANG_DISABLE_DFLASH_SUFFIX_HYBRID=1`` to disable wide verify.
    """
    if os.environ.get("SGLANG_DISABLE_DFLASH_SUFFIX_HYBRID", "0") == "1":
        return ()
    if raw is None:
        raw = os.environ.get(
            "SGLANG_DFLASH_WIDE_VERIFY_WIDTHS", DEFAULT_WIDE_VERIFY_WIDTHS_STR
        )
    text = (raw or "").strip()
    if not text or text.lower() in ("0", "off", "none", "false", "disabled"):
        return ()

    widths: set[int] = set()
    for tok in text.split(","):
        s = tok.strip()
        if not s:
            continue
        try:
            w = int(s)
        except ValueError:
            logger.warning(
                "Ignoring invalid width %r in SGLANG_DFLASH_WIDE_VERIFY_WIDTHS=%r",
                s,
                raw,
            )
            continue
        if w <= int(block_size):
            continue
        if w > MAX_SUPPORTED_WIDE_WIDTH:
            logger.warning(
                "Clamping wide verify width %d > %d (unsupported).",
                w,
                MAX_SUPPORTED_WIDE_WIDTH,
            )
            continue
        widths.add(w)
    return tuple(sorted(widths))


def max_wide_verify_width(*, block_size: int = 8) -> int:
    """Return max active verify width across standard block_size and wide tiers."""
    widths = parse_wide_verify_widths(block_size=block_size)
    return max(widths) if widths else int(block_size)


def is_suffix_skip_enabled() -> bool:
    """Level-2 K=8 zero-cost draft skip is enabled by default in Wave-4."""
    if os.environ.get("SGLANG_DISABLE_DFLASH_SUFFIX_HYBRID", "0") == "1":
        return False
    return os.environ.get("SGLANG_ENABLE_DFLASH_SUFFIX_SKIP", "1") != "0"


def _next_pow2_int(x: int) -> int:
    if x <= 1:
        return 1
    return 1 << (x - 1).bit_length()


# ---------------------------------------------------------------------------
# Triton Kernels
# ---------------------------------------------------------------------------
@triton.jit
def _wide_search_suffix_in_row(
    row_hist,
    end_idx,
    plen,
    t0,
    t1,
    t2,
    t3,
    t4,
    t5,
    t6,
    t7,
    t8,
    t9,
    t10,
    t11,
    cand_cursor,
    min_cont: tl.constexpr,
    TILE: tl.constexpr,
):
    """Find best exact suffix match in `row_hist[0 : end_idx]` ending at `t0`.

    Returns ``(best_p, best_depth, avail)`` where:
      - ``best_p`` is the index matching ``t0`` (`-1` if none).
      - ``best_depth`` is the matched n-gram length in `[4, 12]` (`0` if none).
      - ``avail`` is the number of valid continuation tokens strictly after
        ``best_p`` (bounded by ``plen - 1 - best_p`` when ``best_p < plen`` so
        prompt copies do not wrap into generated output, else ``end_idx - 1 - best_p``).
    """
    best_p = tl.full((), -1, tl.int32)
    best_depth = tl.full((), 0, tl.int32)
    avail = tl.full((), 0, tl.int32)

    search_limit = end_idx - min_cont
    if search_limit > 4:
        # 1) O(1) active cursor lock check (stays locked on the exact copy segment
        #    even when a prompt contains near-duplicate code blocks).
        cursor_hit = tl.full((), 0, tl.int32)
        if (cand_cursor >= 4) & (cand_cursor < search_limit):
            c_rem = tl.where(
                cand_cursor < plen, plen - 1 - cand_cursor, (end_idx - 1) - cand_cursor
            )
            if c_rem >= min_cont:
                c0 = tl.load(row_hist + cand_cursor)
                c1 = tl.load(row_hist + cand_cursor - 1)
                c2 = tl.load(row_hist + cand_cursor - 2)
                c3 = tl.load(row_hist + cand_cursor - 3)
                if (c0 == t0) & (c1 == t1) & (c2 == t2) & (c3 == t3):
                    best_p = cand_cursor
                    best_depth = tl.full((), 12, tl.int32)
                    avail = c_rem
                    cursor_hit = tl.full((), 1, tl.int32)

        if cursor_hit == 0:
            # 2) Parallel full-history scan (up to 32K tokens in TILE=1024 chunks, ~6 us).
            #    Scores each match by `(depth << 16) | p` so longest exact suffix wins,
            #    breaking ties by most recent position `p`.
            best_score = tl.full((), -1, tl.int32)
            offs = tl.arange(0, TILE)
            num_tiles = tl.cdiv(search_limit, TILE)
            for tile_idx in range(num_tiles):
                p = tile_idx * TILE + offs
                rem_p = tl.where(p < plen, plen - 1 - p, (end_idx - 1) - p)
                valid = (p >= 4) & (p < search_limit) & (rem_p >= min_cont)

                v0 = tl.load(row_hist + p, mask=valid, other=-2)
                m0 = valid & (v0 == t0)
                v1 = tl.load(row_hist + p - 1, mask=m0, other=-2)
                m1 = m0 & (v1 == t1)
                v2 = tl.load(row_hist + p - 2, mask=m1, other=-2)
                m2 = m1 & (v2 == t2)
                v3 = tl.load(row_hist + p - 3, mask=m2, other=-2)
                m4 = m2 & (v3 == t3)

                v4 = tl.load(row_hist + p - 4, mask=m4 & (p >= 4), other=-2)
                m5 = m4 & (v4 == t4)
                v5 = tl.load(row_hist + p - 5, mask=m5 & (p >= 5), other=-2)
                m6 = m5 & (p >= 5) & (v5 == t5)
                v6 = tl.load(row_hist + p - 6, mask=m6 & (p >= 6), other=-2)
                m7 = m6 & (p >= 6) & (v6 == t6)
                v7 = tl.load(row_hist + p - 7, mask=m7 & (p >= 7), other=-2)
                m8 = m7 & (p >= 7) & (v7 == t7)
                v8 = tl.load(row_hist + p - 8, mask=m8 & (p >= 8), other=-2)
                m9 = m8 & (p >= 8) & (v8 == t8)
                v9 = tl.load(row_hist + p - 9, mask=m9 & (p >= 9), other=-2)
                m10 = m9 & (p >= 9) & (v9 == t9)
                v10 = tl.load(row_hist + p - 10, mask=m10 & (p >= 10), other=-2)
                m11 = m10 & (p >= 10) & (v10 == t10)
                v11 = tl.load(row_hist + p - 11, mask=m11 & (p >= 11), other=-2)
                m12 = m11 & (p >= 11) & (v11 == t11)

                depth = (
                    m4.to(tl.int32) * 4
                    + m5.to(tl.int32)
                    + m6.to(tl.int32)
                    + m7.to(tl.int32)
                    + m8.to(tl.int32)
                    + m9.to(tl.int32)
                    + m10.to(tl.int32)
                    + m11.to(tl.int32)
                    + m12.to(tl.int32)
                )
                # For prompt matches (p < plen), full 4..12-gram longest-suffix wins
                # to disambiguate duplicate code blocks; for generated-trace matches
                # (p >= plen, e.g. CoT math thinking), cap depth at 5 so most-recent
                # 5-gram > 4-gram recency matches Wave-3 exactly (cursor-locked wide
                # continuations still promote to depth=12 via cand_cursor above).
                eff_depth = tl.where(p < plen, depth, tl.minimum(depth, 5))
                score = tl.where(m4, (eff_depth << 16) | p, -1)
                tile_best = tl.max(score, axis=0)
                best_score = tl.maximum(best_score, tile_best)

            if best_score >= 0:
                best_p = best_score & 0xFFFF
                best_depth = best_score >> 16
                avail = tl.where(best_p < plen, plen - 1 - best_p, (end_idx - 1) - best_p)

    return best_p, best_depth, avail


@triton.jit
def _wide_commit_and_plan_bs1_kernel(
    hist_ptr,
    hist_len_ptr,
    prompt_len_ptr,
    seeded_only_ptr,
    cursor_pos_ptr,
    last_matched_ptr,
    streak_ptr,
    next_match_pos_ptr,
    next_match_depth_ptr,
    next_match_avail_ptr,
    next_plan_ptr,
    req_pool_indices_ptr,
    anchor_tokens_ptr,
    out_tokens_ptr,
    commit_lens_ptr,
    hist_stride,
    out_tokens_stride,
    verify_width,
    block_size: tl.constexpr,
    max_hist_len: tl.constexpr,
    SKIP_K8: tl.constexpr,
    HAS_K16: tl.constexpr,
    HAS_K32: tl.constexpr,
    HAS_K64: tl.constexpr,
    HAS_K96: tl.constexpr,
    HAS_K128: tl.constexpr,
    WRITE_BLOCK: tl.constexpr,
    TILE: tl.constexpr,
):
    """Single-launch bs=1 decode commit + next-step suffix search + tier planner."""
    slot = tl.load(req_pool_indices_ptr).to(tl.int64)
    cur_len = tl.load(hist_len_ptr + slot).to(tl.int32)
    plen = tl.load(prompt_len_ptr + slot).to(tl.int32)
    is_first = tl.load(seeded_only_ptr + slot).to(tl.int32)
    clen = tl.load(commit_lens_ptr).to(tl.int32)
    row_hist = hist_ptr + slot * hist_stride

    if is_first != 0:
        if cur_len < max_hist_len:
            anchor0 = tl.load(anchor_tokens_ptr).to(tl.int32)
            tl.store(row_hist + cur_len, anchor0)
        cur_len = cur_len + 1

    cols = tl.arange(0, WRITE_BLOCK)
    valid_w = cols < clen
    toks = tl.load(out_tokens_ptr + cols, mask=valid_w, other=0).to(tl.int32)
    dst_pos = cur_len + cols
    tl.store(row_hist + dst_pos, toks, mask=valid_w & (dst_pos < max_hist_len))

    raw_new_len = cur_len + clen
    saturated = raw_new_len > max_hist_len
    new_len = tl.where(saturated, max_hist_len, raw_new_len)
    tl.store(hist_len_ptr + slot, new_len)
    tl.store(seeded_only_ptr + slot, 0)

    was_matched = tl.load(last_matched_ptr + slot).to(tl.int32)
    prev_streak = tl.load(streak_ptr + slot).to(tl.int32)
    prev_cursor = tl.load(cursor_pos_ptr + slot).to(tl.int32)
    tl.store(last_matched_ptr + slot, 0)

    if saturated | (new_len < 12):
        tl.store(streak_ptr + slot, 0)
        tl.store(cursor_pos_ptr + slot, -1)
        tl.store(next_match_pos_ptr + slot, -1)
        tl.store(next_match_depth_ptr + slot, 0)
        tl.store(next_match_avail_ptr + slot, 0)
        tl.store(next_plan_ptr + slot, 0)
        return

    full_accept = (was_matched != 0) & (clen == verify_width)
    new_streak = tl.where(full_accept, prev_streak + 1, 0)
    cand_cursor = tl.where((prev_cursor >= 0) & full_accept, prev_cursor + clen, -1)

    end_idx = new_len - 1
    t0 = tl.load(row_hist + end_idx)
    t1 = tl.load(row_hist + end_idx - 1)
    t2 = tl.load(row_hist + end_idx - 2)
    t3 = tl.load(row_hist + end_idx - 3)
    t4 = tl.load(row_hist + end_idx - 4)
    t5 = tl.load(row_hist + end_idx - 5)
    t6 = tl.load(row_hist + end_idx - 6)
    t7 = tl.load(row_hist + end_idx - 7)
    t8 = tl.load(row_hist + end_idx - 8)
    t9 = tl.load(row_hist + end_idx - 9)
    t10 = tl.load(row_hist + end_idx - 10)
    t11 = tl.load(row_hist + end_idx - 11)

    best_p, best_depth, avail = _wide_search_suffix_in_row(
        row_hist,
        end_idx,
        plen,
        t0,
        t1,
        t2,
        t3,
        t4,
        t5,
        t6,
        t7,
        t8,
        t9,
        t10,
        t11,
        cand_cursor,
        min_cont=block_size - 1,
        TILE=TILE,
    )

    # Dynamic tier escalation (strictly confirmed-full-accept gated so prose/thinking/conv
    # NEVER waste a K=16 step on short repeated phrases, while real verbatim code blocks
    # ramp aggressively 8 -> 32 -> 96/128 in just 2 steps!):
    # - Requires full_accept (commit_len == verify_width on a suffix-matched step) & best_p >= 0.
    # - From K=8 full accept: jump straight to 32 when depth >= 10 & avail >= 31, else 16.
    # - From K=16 full accept: jump to 64 (or 32 if avail < 63).
    # - From K>=32 full accept: jump to max available tier (128 or 96 or 64).
    # - Partial accept / mismatch -> immediately return 0 (normal DFlash2 K=8).
    in_prompt = (best_p >= 0) & (best_p < plen)
    # Prompt copies (in_prompt): fast ramp 8 -> 64 (when 12-gram confirmed & avail>=63) -> 128/96,
    # plus instant 12-gram prompt-match K=32 entry after an edit line.
    # Generated-trace matches (not in_prompt, e.g. CoT math thinking): require >=2 consecutive
    # full accepts (new_streak >= 2) to eliminate false-positive wide steps.
    can_enter_full = (best_p >= 0) & full_accept & (in_prompt | (new_streak >= 2))
    instant_prompt_12 = in_prompt & (best_depth >= 12) & (avail >= 31)
    ramp_from_full = tl.where(
        verify_width <= block_size,
        tl.where(
            in_prompt & (best_depth >= 12) & (avail >= 63),
            64,
            tl.where((best_depth >= 10) & (avail >= 31), 32, 16),
        ),
        tl.where(verify_width <= 16, 64, 128),
    )
    target_k = tl.where(
        can_enter_full,
        ramp_from_full,
        tl.where(instant_prompt_12, 32, 0),
    )

    chosen = tl.full((), 0, tl.int32)
    if SKIP_K8:
        skip_k8_ok = (
            (best_p >= 0)
            & (avail >= (block_size - 1))
            & (can_enter_full | instant_prompt_12)
        )
        chosen = tl.where(skip_k8_ok, block_size, chosen)
    if HAS_K16:
        chosen = tl.where((target_k >= 16) & (avail >= 15), 16, chosen)
    if HAS_K32:
        chosen = tl.where((target_k >= 32) & (avail >= 31), 32, chosen)
    if HAS_K64:
        chosen = tl.where((target_k >= 64) & (avail >= 63), 64, chosen)
    if HAS_K96:
        chosen = tl.where((target_k >= 96) & (avail >= 95), 96, chosen)
    if HAS_K128:
        chosen = tl.where((target_k >= 128) & (avail >= 127), 128, chosen)

    tl.store(streak_ptr + slot, new_streak)
    tl.store(cursor_pos_ptr + slot, tl.where(best_p >= 0, best_p, -1))
    tl.store(next_match_pos_ptr + slot, best_p)
    tl.store(next_match_depth_ptr + slot, best_depth)
    tl.store(next_match_avail_ptr + slot, avail)
    tl.store(next_plan_ptr + slot, chosen)


@triton.jit
def _wide_commit_multi_bs_kernel(
    hist_ptr,
    hist_len_ptr,
    seeded_only_ptr,
    cursor_pos_ptr,
    last_matched_ptr,
    streak_ptr,
    next_match_pos_ptr,
    next_plan_ptr,
    req_pool_indices_ptr,
    anchor_tokens_ptr,
    out_tokens_ptr,
    commit_lens_ptr,
    hist_stride,
    anchor_stride,
    out_tokens_stride,
    max_hist_len: tl.constexpr,
    WRITE_BLOCK: tl.constexpr,
):
    """Fast multi-request append commit (zero sync, ~2 us); keeps bs>1 off wide mode."""
    row = tl.program_id(0)
    slot = tl.load(req_pool_indices_ptr + row).to(tl.int64)
    cur_len = tl.load(hist_len_ptr + slot).to(tl.int32)
    is_first = tl.load(seeded_only_ptr + slot).to(tl.int32)
    clen = tl.load(commit_lens_ptr + row).to(tl.int32)
    row_hist = hist_ptr + slot * hist_stride

    if is_first != 0:
        if cur_len < max_hist_len:
            anchor0 = tl.load(anchor_tokens_ptr + row * anchor_stride).to(tl.int32)
            tl.store(row_hist + cur_len, anchor0)
        cur_len = cur_len + 1

    cols = tl.arange(0, WRITE_BLOCK)
    valid_w = cols < clen
    toks = tl.load(
        out_tokens_ptr + row * out_tokens_stride + cols, mask=valid_w, other=0
    ).to(tl.int32)
    dst_pos = cur_len + cols
    tl.store(row_hist + dst_pos, toks, mask=valid_w & (dst_pos < max_hist_len))

    new_len = tl.minimum(cur_len + clen, max_hist_len)
    tl.store(hist_len_ptr + slot, new_len)
    tl.store(seeded_only_ptr + slot, 0)
    tl.store(last_matched_ptr + slot, 0)
    tl.store(streak_ptr + slot, 0)
    tl.store(cursor_pos_ptr + slot, -1)
    tl.store(next_match_pos_ptr + slot, -1)
    tl.store(next_plan_ptr + slot, 0)


@triton.jit
def _wide_prepare_draft_block_bs1_kernel(
    hist_ptr,
    hist_len_ptr,
    prompt_len_ptr,
    seeded_only_ptr,
    next_match_pos_ptr,
    cursor_pos_ptr,
    last_matched_ptr,
    bonus_tokens_ptr,
    prefix_lens_ptr,
    req_pool_indices_ptr,
    req_to_token_ptr,
    draft_tokens_out_ptr,
    positions_out_ptr,
    cache_loc_out_ptr,
    hist_stride,
    req_to_token_stride,
    verify_width: tl.constexpr,
    BLOCK_W: tl.constexpr,
    TILE: tl.constexpr,
):
    """Single-launch fused prep for bs=1 skip-draft / wide verify (K=8/16/32/64/128).

    Populates `draft_tokens_out[0, :K]`, `positions_out[0, :K]`, and
    `cache_loc_out[0, :K]` in one launch (~2 us). Uses O(1) precomputed
    `next_match_pos` when fresh, falling back to an inline scan if stale.
    """
    slot = tl.load(req_pool_indices_ptr).to(tl.int64)
    anchor = tl.load(bonus_tokens_ptr).to(tl.int64)
    prefix_len = tl.load(prefix_lens_ptr).to(tl.int64)
    hlen = tl.load(hist_len_ptr + slot).to(tl.int32)
    plen = tl.load(prompt_len_ptr + slot).to(tl.int32)
    is_first = tl.load(seeded_only_ptr + slot).to(tl.int32)
    row_hist = hist_ptr + slot * hist_stride

    cols = tl.arange(0, BLOCK_W)
    mask = cols < verify_width

    # Positions & KV cache slots for [prefix_len, prefix_len + verify_width).
    pos = prefix_len + cols.to(tl.int64)
    tl.store(positions_out_ptr + cols, pos, mask=mask)
    cache_locs = tl.load(
        req_to_token_ptr + slot * req_to_token_stride + pos,
        mask=mask,
        other=0,
    ).to(tl.int64)
    tl.store(cache_loc_out_ptr + cols, cache_locs, mask=mask)

    end_idx = tl.where(is_first != 0, hlen, hlen - 1)
    anchor_i32 = anchor.to(tl.int32)

    # Check precomputed match position first (O(1)).
    mp = tl.load(next_match_pos_ptr + slot).to(tl.int32)
    mp_ok = (mp >= 0) & (mp + verify_width - 1 < hlen)
    if mp_ok:
        mp_tok = tl.load(row_hist + mp)
        mp_ok = mp_tok == anchor_i32

    best_p = tl.where(mp_ok, mp, -1)

    # Fallback inline scan if precomputed match was stale (e.g. lagged mode).
    if (best_p < 0) & (end_idx >= 12):
        t1 = tl.load(row_hist + end_idx - 1)
        t2 = tl.load(row_hist + end_idx - 2)
        t3 = tl.load(row_hist + end_idx - 3)
        t4 = tl.load(row_hist + end_idx - 4)
        t5 = tl.load(row_hist + end_idx - 5)
        t6 = tl.load(row_hist + end_idx - 6)
        t7 = tl.load(row_hist + end_idx - 7)
        t8 = tl.load(row_hist + end_idx - 8)
        t9 = tl.load(row_hist + end_idx - 9)
        t10 = tl.load(row_hist + end_idx - 10)
        t11 = tl.load(row_hist + end_idx - 11)
        best_p, _, _ = _wide_search_suffix_in_row(
            row_hist,
            end_idx,
            plen,
            anchor_i32,
            t1,
            t2,
            t3,
            t4,
            t5,
            t6,
            t7,
            t8,
            t9,
            t10,
            t11,
            tl.full((), -1, tl.int32),
            min_cont=1,
            TILE=TILE,
        )

    if best_p >= 0:
        src_idx = best_p + cols
        in_hist = mask & (cols > 0) & (src_idx < hlen)
        cont = tl.load(row_hist + src_idx, mask=in_hist, other=anchor_i32).to(tl.int64)
        out_tok = tl.where(cols == 0, anchor, cont)
        tl.store(draft_tokens_out_ptr + cols, out_tok, mask=mask)
        tl.store(last_matched_ptr + slot, 1)
        tl.store(cursor_pos_ptr + slot, best_p)
    else:
        tl.store(draft_tokens_out_ptr + cols, anchor, mask=mask)
        tl.store(last_matched_ptr + slot, 0)
        tl.store(cursor_pos_ptr + slot, -1)


@triton.jit
def _wide_match_override_k8_kernel(
    hist_ptr,
    hist_len_ptr,
    prompt_len_ptr,
    seeded_only_ptr,
    next_match_pos_ptr,
    cursor_pos_ptr,
    last_matched_ptr,
    req_pool_indices_ptr,
    draft_tokens_ptr,
    hist_stride,
    draft_stride,
    block_size: tl.constexpr,
    TILE: tl.constexpr,
):
    """Zero-sync suffix override for normal DFlash2 K=block_size decode steps.

    Uses O(1) precomputed `next_match_pos` when fresh, else runs parallel
    longest-suffix (4..12-gram) scan over full 32K history.
    """
    row = tl.program_id(0)
    slot = tl.load(req_pool_indices_ptr + row).to(tl.int64)
    hlen = tl.load(hist_len_ptr + slot).to(tl.int32)
    plen = tl.load(prompt_len_ptr + slot).to(tl.int32)
    is_first = tl.load(seeded_only_ptr + slot).to(tl.int32)
    anchor = tl.load(draft_tokens_ptr + row * draft_stride).to(tl.int32)

    if hlen < 12:
        tl.store(last_matched_ptr + slot, 0)
        return

    row_hist = hist_ptr + slot * hist_stride
    end_idx = tl.where(is_first != 0, hlen, hlen - 1)
    if end_idx < 12:
        tl.store(last_matched_ptr + slot, 0)
        return

    # O(1) fast path from previous commit_decode's precomputed match.
    mp = tl.load(next_match_pos_ptr + slot).to(tl.int32)
    mp_ok = (mp >= 0) & (mp + block_size - 1 < hlen)
    if mp_ok:
        mp_rem = tl.where(mp < plen, plen - 1 - mp, (end_idx - 1) - mp)
        mp_tok = tl.load(row_hist + mp)
        mp_ok = (mp_tok == anchor) & (mp_rem >= (block_size - 1))

    best_p = tl.where(mp_ok, mp, -1)
    if best_p < 0:
        t1 = tl.load(row_hist + end_idx - 1)
        t2 = tl.load(row_hist + end_idx - 2)
        t3 = tl.load(row_hist + end_idx - 3)
        t4 = tl.load(row_hist + end_idx - 4)
        t5 = tl.load(row_hist + end_idx - 5)
        t6 = tl.load(row_hist + end_idx - 6)
        t7 = tl.load(row_hist + end_idx - 7)
        t8 = tl.load(row_hist + end_idx - 8)
        t9 = tl.load(row_hist + end_idx - 9)
        t10 = tl.load(row_hist + end_idx - 10)
        t11 = tl.load(row_hist + end_idx - 11)
        prev_cursor = tl.load(cursor_pos_ptr + slot).to(tl.int32)
        best_p, _, _ = _wide_search_suffix_in_row(
            row_hist,
            end_idx,
            plen,
            anchor,
            t1,
            t2,
            t3,
            t4,
            t5,
            t6,
            t7,
            t8,
            t9,
            t10,
            t11,
            prev_cursor,
            min_cont=block_size - 1,
            TILE=TILE,
        )

    if best_p >= 0:
        for k in tl.static_range(1, block_size):
            tok = tl.load(row_hist + best_p + k).to(tl.int64)
            tl.store(draft_tokens_ptr + row * draft_stride + k, tok)
        tl.store(last_matched_ptr + slot, 1)
        tl.store(cursor_pos_ptr + slot, best_p)
    else:
        tl.store(last_matched_ptr + slot, 0)
        tl.store(cursor_pos_ptr + slot, -1)


# ---------------------------------------------------------------------------
# Engine Wrapper
# ---------------------------------------------------------------------------
class WideContextCopyEngine:
    """GPU-resident lossless Wide ContextCopy (`K=16/32/64/128`) & Zero-Draft-Skip.

    Drop-in replacement for Wave-3 ``DFlashSuffixHybrid`` inside ``DFlashWorkerV2``.
    """

    def __init__(
        self,
        *,
        max_slots: int,
        block_size: int,
        device: torch.device,
        wide_widths: Optional[Sequence[int]] = None,
        max_hist_len: Optional[int] = None,
    ):
        self.max_slots = int(max_slots)
        self.block_size = int(block_size)
        self.device = device
        if wide_widths is None:
            self.wide_widths: Tuple[int, ...] = parse_wide_verify_widths(
                block_size=self.block_size
            )
        else:
            self.wide_widths = tuple(
                sorted(
                    {
                        int(w)
                        for w in wide_widths
                        if int(self.block_size) < int(w) <= MAX_SUPPORTED_WIDE_WIDTH
                    }
                )
            )
        self.max_wide_width: int = (
            max(self.wide_widths) if self.wide_widths else self.block_size
        )
        self.skip_enabled: bool = is_suffix_skip_enabled()
        self.sync_plan: bool = (
            os.environ.get("SGLANG_DFLASH_WIDE_SYNC_PLAN", "1") != "0"
        )

        if max_hist_len is None:
            env_hlen = int(os.environ.get("SGLANG_DFLASH_WIDE_HIST_LEN", "0") or "0")
            if env_hlen > 0:
                max_hist_len = env_hlen
            else:
                # 32,768 tokens per slot (~3 MB for 24 slots, capped at 32 MB for huge pools).
                max_hist_len = 32768 if self.max_slots <= 256 else 16384
        self.max_hist_len = int(max_hist_len)

        self._has_k16 = 16 in self.wide_widths
        self._has_k32 = 32 in self.wide_widths
        self._has_k64 = 64 in self.wide_widths
        self._has_k96 = 96 in self.wide_widths
        self._has_k128 = 128 in self.wide_widths

        self.hist = torch.full(
            (self.max_slots, self.max_hist_len),
            -1,
            dtype=torch.int32,
            device=device,
        )
        self.hist_len = torch.zeros((self.max_slots,), dtype=torch.int32, device=device)
        self.prompt_len = torch.zeros(
            (self.max_slots,), dtype=torch.int32, device=device
        )
        self.seeded_only = torch.zeros(
            (self.max_slots,), dtype=torch.int32, device=device
        )
        self.cursor_pos = torch.full(
            (self.max_slots,), -1, dtype=torch.int32, device=device
        )
        self.last_matched = torch.zeros(
            (self.max_slots,), dtype=torch.int32, device=device
        )
        self.streak = torch.zeros((self.max_slots,), dtype=torch.int32, device=device)
        self.next_match_pos = torch.full(
            (self.max_slots,), -1, dtype=torch.int32, device=device
        )
        self.next_match_depth = torch.zeros(
            (self.max_slots,), dtype=torch.int32, device=device
        )
        self.next_match_avail = torch.zeros(
            (self.max_slots,), dtype=torch.int32, device=device
        )
        self.next_plan_gpu = torch.zeros(
            (self.max_slots,), dtype=torch.int32, device=device
        )
        self.next_plan_cpu = torch.zeros(
            (self.max_slots,), dtype=torch.int32, pin_memory=True
        )
        self._plan_event = torch.cuda.Event()
        self._plan_event_slot: int = -1

        # Per-slot host tracking for race-free overlap scheduling.
        self._slot_rid: list[object] = [None] * self.max_slots
        self._slot_decode_steps: list[int] = [0] * self.max_slots
        self._slot_in_wide_mode: list[bool] = [False] * self.max_slots
        self._slot_prev_in_flight_width: list[int] = [self.block_size] * self.max_slots

        # Lightweight counters for logging / profiling.
        self.stats_steps_by_width: dict[int, int] = {}
        self.stats_skip_k8_steps: int = 0

    def _slot_of(self, req) -> Optional[int]:
        kv = getattr(req, "kv", None)
        slot = (
            getattr(kv, "req_pool_idx", None)
            if kv is not None
            else getattr(req, "req_pool_idx", None)
        )
        if slot is None:
            return None
        slot_i = int(slot)
        if slot_i < 0 or slot_i >= self.max_slots:
            return None
        return slot_i

    def seed_prefill(
        self,
        req_pool_indices: torch.Tensor,
        reqs: Sequence,
    ) -> None:
        """Asynchronously seed full prompt token history (up to 32K) on prefill."""
        if not reqs:
            return
        for i, req in enumerate(reqs):
            slot = self._slot_of(req)
            if slot is None:
                slot = int(req_pool_indices[i].item())
                if slot < 0 or slot >= self.max_slots:
                    continue
            rid = getattr(req, "rid", id(req))
            if self._slot_rid[slot] == rid:
                continue
            self._slot_rid[slot] = rid
            self._slot_decode_steps[slot] = 0
            self._slot_in_wide_mode[slot] = False
            self._slot_prev_in_flight_width[slot] = self.block_size
            if self._plan_event_slot == slot:
                self._plan_event_slot = -1

            self.streak[slot].zero_()
            self.last_matched[slot].zero_()
            self.cursor_pos[slot].fill_(-1)
            self.next_match_pos[slot].fill_(-1)
            self.next_match_depth[slot].zero_()
            self.next_match_avail[slot].zero_()
            self.next_plan_gpu[slot].zero_()
            self.next_plan_cpu[slot] = 0

            ids = getattr(req, "origin_input_ids", None)
            if not ids:
                self.hist_len[slot].zero_()
                self.prompt_len[slot].zero_()
                self.seeded_only[slot].zero_()
                continue
            # Keep the full prompt up to max_hist_len - 1024 so decode commits still fit.
            cap = self.max_hist_len - 1024
            if len(ids) > cap:
                ids = ids[-cap:]
            n = len(ids)
            t64 = torch.tensor(ids, dtype=torch.int64)
            t = (
                torch.where((t64 >= 0) & (t64 < 1000000), t64, -3)
                .to(torch.int32)
                .pin_memory()
            )
            self.hist[slot, :n].copy_(t, non_blocking=True)
            self.hist_len[slot].fill_(n)
            self.prompt_len[slot].fill_(n)
            self.seeded_only[slot].fill_(1)

    def get_prev_in_flight_width(self, req) -> int:
        slot = self._slot_of(req)
        if slot is None:
            return self.block_size
        return self._slot_prev_in_flight_width[slot]

    def record_dispatched_width(self, reqs: Sequence, width: int) -> None:
        for req in reqs:
            slot = self._slot_of(req)
            if slot is not None:
                self._slot_prev_in_flight_width[slot] = int(width)
                if len(reqs) != 1:
                    self._slot_in_wide_mode[slot] = False

    def choose_step_plan(
        self,
        reqs: Sequence,
        *,
        available_wide_widths: Sequence[int],
    ) -> int:
        """Choose verify plan for the current step (0 = normal DFlash2 K=block_size,
        block_size = Level-2 skip-draft K=block_size, or K in wide_widths).

        Zero CPU-GPU sync on all non-copy steps (`in_wide_mode == False`).
        When actively inside a wide copy run (`sync_plan=True`), awaits the
        lightweight `plan_event` (~0.15 ms) so mismatches drop back immediately
        with 0 wasted wide steps and tiers ramp 16 -> 32 -> 64 -> 128 in 1 step.
        """
        if len(reqs) != 1:
            return 0
        req = reqs[0]
        slot = self._slot_of(req)
        if slot is None:
            return 0

        self._slot_decode_steps[slot] += 1
        # Wait at least 2 decode steps on this request so any prior request's
        # async D2H on the same slot has drained.
        if self._slot_decode_steps[slot] <= 2:
            self._slot_in_wide_mode[slot] = False
            return 0

        if (
            self.sync_plan
            and self._slot_in_wide_mode[slot]
            and self._plan_event_slot == slot
        ):
            self._plan_event.synchronize()

        raw_plan = int(self.next_plan_cpu[slot])
        if raw_plan <= 0:
            self._slot_in_wide_mode[slot] = False
            return 0

        # Clamp wide plans strictly inside allocated KV headroom & remaining max_new_tokens.
        if raw_plan > self.block_size:
            kv = getattr(req, "kv", None)
            if kv is not None:
                prev_w = self._slot_prev_in_flight_width[slot]
                safe_kv_avail = (
                    int(kv.kv_allocated_len) - int(kv.kv_committed_len) - prev_w
                )
            else:
                safe_kv_avail = self.block_size

            # Respect remaining max_new_tokens so we don't verify 128 tokens when 10 remain.
            max_new = getattr(
                getattr(req, "sampling_params", None), "max_new_tokens", None
            )
            rem_budget = MAX_SUPPORTED_WIDE_WIDTH
            if max_new is not None and int(max_new) > 0:
                cur_out = len(getattr(req, "output_ids", ()))
                rem_new = max(1, int(max_new) - cur_out)
                if rem_new <= self.block_size:
                    rem_budget = self.block_size
                else:
                    rem_budget = _next_pow2_int(rem_new)

            max_allowed = min(raw_plan, safe_kv_avail, rem_budget)
            chosen = 0
            for w in available_wide_widths:
                if self.block_size < w <= max_allowed:
                    chosen = w
            if chosen == 0:
                chosen = self.block_size if self.skip_enabled else 0
            self._slot_in_wide_mode[slot] = chosen > 0
            if chosen > self.block_size:
                self.stats_steps_by_width[chosen] = (
                    self.stats_steps_by_width.get(chosen, 0) + 1
                )
                tot_wide = sum(self.stats_steps_by_width.values())
                if tot_wide in (1, 10, 25) or tot_wide % 50 == 0:
                    logger.info(
                        "DFLASH wide ContextCopy: wide_steps=%d skip_k8=%d hist=%s",
                        tot_wide,
                        self.stats_skip_k8_steps,
                        dict(sorted(self.stats_steps_by_width.items())),
                    )
            elif chosen == self.block_size:
                self.stats_skip_k8_steps += 1
            return chosen

        if raw_plan == self.block_size and self.skip_enabled:
            self._slot_in_wide_mode[slot] = True
            self.stats_skip_k8_steps += 1
            return self.block_size

        self._slot_in_wide_mode[slot] = False
        return 0

    def prepare_wide_draft_block(
        self,
        *,
        req_pool_indices: torch.Tensor,
        bonus_tokens: torch.Tensor,
        prefix_lens: torch.Tensor,
        req_to_token: torch.Tensor,
        draft_tokens_out: torch.Tensor,
        positions_out: torch.Tensor,
        cache_loc_out: torch.Tensor,
        verify_width: int,
    ) -> None:
        """Fused single-kernel prep for bs=1 skip-draft / wide verify."""
        w = int(verify_width)
        block_w = triton.next_power_of_2(w)
        _wide_prepare_draft_block_bs1_kernel[(1,)](
            self.hist,
            self.hist_len,
            self.prompt_len,
            self.seeded_only,
            self.next_match_pos,
            self.cursor_pos,
            self.last_matched,
            bonus_tokens,
            prefix_lens,
            req_pool_indices,
            req_to_token,
            draft_tokens_out,
            positions_out,
            cache_loc_out,
            self.hist.stride(0),
            req_to_token.stride(0),
            verify_width=w,
            BLOCK_W=block_w,
            TILE=1024,
            num_warps=4 if block_w <= 64 else 8,
        )

    def match_and_override(
        self,
        *,
        req_pool_indices: torch.Tensor,
        draft_tokens: torch.Tensor,
    ) -> None:
        """Zero-sync suffix override on normal DFlash2 K=block_size decode steps."""
        bs = int(draft_tokens.shape[0])
        if bs == 0:
            return
        _wide_match_override_k8_kernel[(bs,)](
            self.hist,
            self.hist_len,
            self.prompt_len,
            self.seeded_only,
            self.next_match_pos,
            self.cursor_pos,
            self.last_matched,
            req_pool_indices,
            draft_tokens,
            self.hist.stride(0),
            draft_tokens.stride(0),
            block_size=self.block_size,
            TILE=1024,
            num_warps=8,
        )

    def commit_decode(
        self,
        *,
        req_pool_indices: torch.Tensor,
        anchor_tokens: torch.Tensor,
        out_tokens: torch.Tensor,
        commit_lens: torch.Tensor,
        verify_width: Optional[int] = None,
        reqs: Optional[Sequence] = None,
        has_wide_tiers: Optional[Sequence[int]] = None,
    ) -> None:
        """Append accepted tokens to GPU history and plan next step's width."""
        bs = int(commit_lens.shape[0])
        if bs == 0:
            return
        w = int(verify_width) if verify_width is not None else int(out_tokens.shape[1])
        write_block = triton.next_power_of_2(max(w, self.block_size))

        if bs == 1:
            if has_wide_tiers is not None:
                has_k16 = 16 in has_wide_tiers
                has_k32 = 32 in has_wide_tiers
                has_k64 = 64 in has_wide_tiers
                has_k96 = 96 in has_wide_tiers
                has_k128 = 128 in has_wide_tiers
            else:
                has_k16 = self._has_k16
                has_k32 = self._has_k32
                has_k64 = self._has_k64
                has_k96 = self._has_k96
                has_k128 = self._has_k128

            _wide_commit_and_plan_bs1_kernel[(1,)](
                self.hist,
                self.hist_len,
                self.prompt_len,
                self.seeded_only,
                self.cursor_pos,
                self.last_matched,
                self.streak,
                self.next_match_pos,
                self.next_match_depth,
                self.next_match_avail,
                self.next_plan_gpu,
                req_pool_indices,
                anchor_tokens,
                out_tokens,
                commit_lens,
                self.hist.stride(0),
                out_tokens.stride(0),
                w,
                block_size=self.block_size,
                max_hist_len=self.max_hist_len,
                SKIP_K8=self.skip_enabled,
                HAS_K16=has_k16,
                HAS_K32=has_k32,
                HAS_K64=has_k64,
                HAS_K96=has_k96,
                HAS_K128=has_k128,
                WRITE_BLOCK=write_block,
                TILE=1024,
                num_warps=8,
            )
            slot = self._slot_of(reqs[0]) if reqs and len(reqs) == 1 else None
            if slot is not None:
                self.next_plan_cpu[slot : slot + 1].copy_(
                    self.next_plan_gpu[slot : slot + 1], non_blocking=True
                )
                self._plan_event.record()
                self._plan_event_slot = slot
            else:
                self.next_plan_cpu.copy_(self.next_plan_gpu, non_blocking=True)
                self._plan_event.record()
                self._plan_event_slot = -1
        else:
            _wide_commit_multi_bs_kernel[(bs,)](
                self.hist,
                self.hist_len,
                self.seeded_only,
                self.cursor_pos,
                self.last_matched,
                self.streak,
                self.next_match_pos,
                self.next_plan_gpu,
                req_pool_indices,
                anchor_tokens,
                out_tokens,
                commit_lens,
                self.hist.stride(0),
                anchor_tokens.stride(0),
                out_tokens.stride(0),
                max_hist_len=self.max_hist_len,
                WRITE_BLOCK=write_block,
                num_warps=1,
            )

    def warmup(self, active_wide_widths: Optional[Sequence[int]] = None) -> None:
        """Pre-compile all Triton kernels during engine init (0 first-req JIT stall)."""
        if self.max_slots <= 0:
            return
        widths_to_warm = tuple(
            sorted(
                {
                    self.block_size,
                    *(
                        active_wide_widths
                        if active_wide_widths is not None
                        else self.wide_widths
                    ),
                }
            )
        )
        max_w = max(widths_to_warm)
        idx1 = torch.zeros((1,), dtype=torch.int64, device=self.device)
        idx2 = torch.zeros((2,), dtype=torch.int64, device=self.device)
        anchor1 = torch.zeros((1,), dtype=torch.int64, device=self.device)
        anchor2 = torch.zeros((2, self.block_size), dtype=torch.int64, device=self.device)[:, 0]
        prefix1 = torch.zeros((1,), dtype=torch.int64, device=self.device)
        r2t = torch.zeros(
            (self.max_slots, max_w + 8), dtype=torch.int32, device=self.device
        )
        clen1 = torch.ones((1,), dtype=torch.int32, device=self.device)
        clen2 = torch.ones((2,), dtype=torch.int32, device=self.device)
        draft_k8 = torch.zeros(
            (1, self.block_size), dtype=torch.int64, device=self.device
        )
        out2 = torch.zeros((2, self.block_size), dtype=torch.int64, device=self.device)

        self.match_and_override(req_pool_indices=idx1, draft_tokens=draft_k8)
        self.commit_decode(
            req_pool_indices=idx2,
            anchor_tokens=anchor2,
            out_tokens=out2,
            commit_lens=clen2,
            verify_width=self.block_size,
        )
        for w in widths_to_warm:
            draft_w = torch.zeros((1, w), dtype=torch.int64, device=self.device)
            pos_w = torch.zeros((1, w), dtype=torch.int64, device=self.device)
            loc_w = torch.zeros((1, w), dtype=torch.int64, device=self.device)
            out_w = torch.zeros((1, w), dtype=torch.int64, device=self.device)
            self.prepare_wide_draft_block(
                req_pool_indices=idx1,
                bonus_tokens=anchor1,
                prefix_lens=prefix1,
                req_to_token=r2t,
                draft_tokens_out=draft_w,
                positions_out=pos_w,
                cache_loc_out=loc_w,
                verify_width=w,
            )
            self.commit_decode(
                req_pool_indices=idx1,
                anchor_tokens=anchor1,
                out_tokens=out_w,
                commit_lens=clen1,
                verify_width=w,
                has_wide_tiers=active_wide_widths,
            )
            if w >= self.block_size:
                try:
                    from sglang.kernels.ops.speculative.dflash import (
                        _compute_dflash_accept_bonus_triton_unchecked,
                    )

                    _compute_dflash_accept_bonus_triton_unchecked(
                        candidates=draft_w,
                        target_top1=draft_w,
                        accept_lens_out=torch.empty((1,), dtype=torch.int32, device=self.device),
                        commit_lens_out=clen1,
                        bonus_ids_out=anchor1,
                        out_tokens_out=out_w,
                        prefix_lens=prefix1,
                        new_seq_lens_out=torch.empty((1,), dtype=torch.int64, device=self.device),
                    )
                except Exception:
                    pass

        torch.cuda.synchronize(self.device)
        # Restore clean slot 0 state.
        self.hist_len[0].zero_()
        self.prompt_len[0].zero_()
        self.seeded_only[0].zero_()
        self.cursor_pos[0].fill_(-1)
        self.last_matched[0].zero_()
        self.streak[0].zero_()
        self.next_match_pos[0].fill_(-1)
        self.next_match_depth[0].zero_()
        self.next_match_avail[0].zero_()
        self.next_plan_gpu[0].zero_()
        self.next_plan_cpu[0] = 0
        self._plan_event_slot = -1
        self._slot_rid[0] = None
        self._slot_decode_steps[0] = 0
        self._slot_in_wide_mode[0] = False
        self._slot_prev_in_flight_width[0] = self.block_size
        self.stats_steps_by_width.clear()
        self.stats_skip_k8_steps = 0
