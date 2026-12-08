# SPDX-License-Identifier: Apache-2.0
"""Fast CUDA-graph-capturable Wide Target Verify (K=16/32/64/128, bs=1) for GDN.

Supports lossless Wide ContextCopy verification widths K > speculative_num_draft_tokens
without bloating per-request ReplaySSM rings or intermediate_conv_window buffers:
  - One shared 1-request scratch pool (attached to mamba_pool, shared across all
    secondary width attn_backends and eager fallback).
  - Forward (per GDN layer):
      1. causal_conv1d_update into deduplicated as_strided wide conv window (read-only on conv_states).
      2. fused_gdn_prefill_prepare writing L2-normed k, v, FP32 alpha/beta directly into static scratch.
      3. FlashInfer SM120 chunk_gated_delta_rule (use_cp=False, read-only on ssm_states[slot])
         writing final post-K state into state_buf[layer_idx] (and optional mid-checkpoint @ 64
         into state_buf[num_layers + layer_idx] when K > 64).
  - Commit (single 30-layer Triton launch, zero D2H syncs):
      - Full accept (a == K, no radix track): direct vectorized copy from state_buf[layer_idx].
      - Partial accept (a < K) or radix track crossing: FP32 exact delta-rule replay from h0
        (or mid-checkpoint @ 64 when K > 64 and a >= 64), snapshotting track_step on the fly.
      - Plus fused_conv_window_scatter_with_mask from deduplicated wide conv window.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Sequence

import torch
import triton
import triton.language as tl

WIDE_VERIFY_MID_CHECKPOINT_STEP = 64
_DEFAULT_WIDE_VERIFY_WIDTHS = "16,32,64,128"


def parse_wide_verify_widths(is_dflash: bool = True) -> tuple[int, ...]:
    """Parse SGLANG_DFLASH_WIDE_VERIFY_WIDTHS into sorted positive ints."""
    raw = os.environ.get("SGLANG_DFLASH_WIDE_VERIFY_WIDTHS")
    if raw is None:
        if not is_dflash:
            return ()
        raw = _DEFAULT_WIDE_VERIFY_WIDTHS
    cleaned = raw.strip().lower()
    if cleaned in ("", "0", "off", "false", "none", "disable", "disabled"):
        return ()
    widths: set[int] = set()
    for part in cleaned.replace(";", ",").replace(" ", ",").split(","):
        part = part.strip()
        if not part:
            continue
        val = int(part)
        if val > 0:
            widths.add(val)
    return tuple(sorted(widths))


def parse_wide_verify_max_k(is_dflash: bool = True) -> int:
    """Largest configured wide verify width (0 when wide verify is disabled)."""
    widths = parse_wide_verify_widths(is_dflash=is_dflash)
    return max(widths) if widths else 0


class GDNWideVerifyScratch:
    """Shared 1-request static buffers for bs=1 Wide Target Verify across all GDN layers."""

    def __init__(
        self,
        *,
        mamba_layer_ids: Sequence[int],
        num_q_heads: int,
        num_k_heads: int,
        num_v_heads: int,
        head_k_dim: int,
        head_v_dim: int,
        conv_dim: int,
        conv_state_len: int,
        conv_dtype: torch.dtype,
        ssm_dtype: torch.dtype,
        max_k: int,
        device: torch.device,
        has_final_state: bool = True,
        has_mid_ckpt: Optional[bool] = None,
    ) -> None:
        self.mamba_layer_ids: List[int] = list(mamba_layer_ids)
        self.num_layers = len(self.mamba_layer_ids)
        self.layer_id_to_idx: Dict[int, int] = {
            lid: idx for idx, lid in enumerate(self.mamba_layer_ids)
        }
        self.num_q_heads = int(num_q_heads)
        self.num_k_heads = int(num_k_heads)
        self.num_v_heads = int(num_v_heads)
        self.head_k_dim = int(head_k_dim)
        self.head_v_dim = int(head_v_dim)
        self.conv_dim = int(conv_dim)
        self.conv_state_len = int(conv_state_len)
        self.conv_dtype = conv_dtype
        self.ssm_dtype = ssm_dtype
        self.max_k = int(max_k)
        self.device = torch.device(device)
        self.has_final_state = bool(has_final_state)
        self.has_mid_ckpt = (
            (self.has_final_state and self.max_k >= WIDE_VERIFY_MID_CHECKPOINT_STEP * 2)
            if has_mid_ckpt is None
            else (bool(has_mid_ckpt) and self.has_final_state)
        )

        L = self.num_layers
        # Deduplicated sliding-window physical buffer: [L, 1, max_k + state_len - 1, conv_dim]
        # Viewed as [L, 1, max_k, conv_dim, state_len] with exact overlapping strides.
        self.conv_phys = torch.zeros(
            (L, 1, self.max_k + self.conv_state_len - 1, self.conv_dim),
            dtype=conv_dtype,
            device=self.device,
        )
        self.conv_view = self.conv_phys.as_strided(
            (L, 1, self.max_k, self.conv_dim, self.conv_state_len),
            (
                self.conv_phys.stride(0),
                self.conv_phys.stride(1),
                self.conv_dim,
                1,
                self.conv_dim,
            ),
        )

        # Post-conv L2-normalized K, V, and FP32 alpha/beta per layer for exact rollback.
        self.k_buf = torch.empty(
            (L, self.max_k, self.num_k_heads, self.head_k_dim),
            dtype=conv_dtype,
            device=self.device,
        )
        self.v_buf = torch.empty(
            (L, self.max_k, self.num_v_heads, self.head_v_dim),
            dtype=conv_dtype,
            device=self.device,
        )
        self.alpha_buf = torch.empty(
            (L, self.max_k, self.num_v_heads),
            dtype=torch.float32,
            device=self.device,
        )
        self.beta_buf = torch.empty(
            (L, self.max_k, self.num_v_heads),
            dtype=torch.float32,
            device=self.device,
        )

        # Transient Q & output buffers reused sequentially across layers.
        self.q_tmp = torch.empty(
            (self.max_k, self.num_q_heads, self.head_k_dim),
            dtype=conv_dtype,
            device=self.device,
        )
        self.out_tmp = torch.empty(
            (self.max_k, self.num_v_heads, self.head_v_dim),
            dtype=conv_dtype,
            device=self.device,
        )

        # State checkpoint buffer:
        #   compact (has_final_state=False): 1 shared dump slot (1 MiB, saves 60 MiB in tight VRAM)
        #   final-only (has_mid_ckpt=False): L slots [0..L-1] (30 MiB)
        #   full (has_mid_ckpt=True):        2*L+1 slots [0..L-1] final, [L..2*L-1] mid@64, [2*L] dump
        if not self.has_final_state:
            state_slots = 1
        elif not self.has_mid_ckpt:
            state_slots = L
        else:
            state_slots = L * 2 + 1
        self.state_buf = torch.zeros(
            (state_slots, self.num_v_heads, self.head_v_dim, self.head_k_dim),
            dtype=ssm_dtype,
            device=self.device,
        )

        # Pre-allocated static index tensors for zero-allocation CUDA graph capture/replay.
        self.zero_i32 = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self.layer_indices_i32 = (
            [torch.tensor([i], dtype=torch.int32, device=self.device) for i in range(L)]
            if self.has_final_state
            else [self.zero_i32 for _ in range(L)]
        )
        self.layer_ckpt_indices_i32 = (
            [
                torch.tensor([L + i, 2 * L], dtype=torch.int32, device=self.device)
                for i in range(L)
            ]
            if self.has_mid_ckpt
            else []
        )
        self.ckpt_cu_2 = torch.tensor([0, 2], dtype=torch.int32, device=self.device)
        # Transient post-conv output buffer [max_k, conv_dim] reused across layers.
        self.conv_out_tmp = torch.empty(
            (self.max_k, self.conv_dim),
            dtype=conv_dtype,
            device=self.device,
        )
        self._cu_seqlens_cache: Dict[int, torch.Tensor] = {}
        for k in (16, 32, 64, 128):
            if k <= self.max_k:
                self._cu_seqlens_cache[k] = torch.tensor(
                    [0, k], dtype=torch.int32, device=self.device
                )

    def get_cu_seqlens(self, width: int) -> torch.Tensor:
        cu = self._cu_seqlens_cache.get(width)
        if cu is None:
            cu = torch.tensor([0, int(width)], dtype=torch.int32, device=self.device)
            self._cu_seqlens_cache[width] = cu
        return cu


@triton.jit
def _commit_gdn_wide_verify_kernel(
    temporal_ptr,  # [num_layers, num_slots, HV, V, K]
    state_buf_ptr,  # [2*num_layers + 1, HV, V, K]
    k_buf_ptr,  # [num_layers, max_k, H, K]
    v_buf_ptr,  # [num_layers, max_k, HV, V]
    alpha_buf_ptr,  # [num_layers, max_k, HV]  fp32
    beta_buf_ptr,  # [num_layers, max_k, HV]  fp32
    state_indices_ptr,  # [1] int
    accept_lens_ptr,  # [1] int  (1..VERIFY_WIDTH)
    track_indices_ptr,  # [1] int  (only read if HAS_TRACK)
    track_steps_ptr,  # [1] int  (only read if HAS_TRACK)
    stride_t_layer: tl.constexpr,
    stride_t_slot: tl.constexpr,
    stride_t_hv: tl.constexpr,
    stride_t_v: tl.constexpr,
    stride_sb_slot: tl.constexpr,
    stride_k_layer: tl.constexpr,
    stride_k_t: tl.constexpr,
    stride_v_layer: tl.constexpr,
    stride_v_t: tl.constexpr,
    stride_ab_layer: tl.constexpr,
    stride_ab_t: tl.constexpr,
    NUM_LAYERS: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    VERIFY_WIDTH: tl.constexpr,
    HAS_FINAL_STATE: tl.constexpr,
    HAS_MID_CKPT: tl.constexpr,
    MID_STEP: tl.constexpr,
    HAS_TRACK: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
):
    i_v = tl.program_id(0)
    i_l = tl.program_id(1)
    i_hv = tl.program_id(2)
    i_h = i_hv // (HV // H)

    slot = tl.load(state_indices_ptr).to(tl.int64)
    if slot <= NULL_BLOCK_ID:
        return
    accept_len = tl.load(accept_lens_ptr).to(tl.int32)
    if accept_len <= 0:
        return
    accept_len = tl.minimum(accept_len, VERIFY_WIDTH)

    do_track = False
    track_slot = tl.full((), 0, dtype=tl.int64)
    track_step = tl.full((), -1, dtype=tl.int32)
    if HAS_TRACK:
        track_slot = tl.load(track_indices_ptr).to(tl.int64)
        track_step = tl.load(track_steps_ptr).to(tl.int32)
        do_track = (
            (track_slot > NULL_BLOCK_ID)
            & (track_step >= 0)
            & (track_step < accept_len)
        )

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_k[:, None] & mask_v[None, :]

    p_h_dst = (
        temporal_ptr
        + i_l * stride_t_layer
        + slot * stride_t_slot
        + i_hv * stride_t_hv
        + o_v[None, :] * stride_t_v
        + o_k[:, None]
    )

    # Fast path: full accept with no mid-window radix checkpoint -> zero-recompute copy.
    if HAS_FINAL_STATE:
        if (accept_len == VERIFY_WIDTH) & (not do_track):
            p_h_final = (
                state_buf_ptr
                + i_l * stride_sb_slot
                + i_hv * V * K
                + o_v[None, :] * K
                + o_k[:, None]
            )
            h_final = tl.load(p_h_final, mask=mask_h, other=0.0)
            tl.store(p_h_dst, h_final.to(p_h_dst.dtype.element_ty), mask=mask_h)
            return

    # Partial accept or radix checkpoint crossing: replay exact delta rule in FP32.
    use_mid = False
    if HAS_MID_CKPT:
        use_mid = (accept_len >= MID_STEP) & ((not do_track) | (track_step >= MID_STEP))

    if use_mid:
        p_h_mid = (
            state_buf_ptr
            + (NUM_LAYERS + i_l) * stride_sb_slot
            + i_hv * V * K
            + o_v[None, :] * K
            + o_k[:, None]
        )
        b_h = tl.load(p_h_mid, mask=mask_h, other=0.0).to(tl.float32)
        start_t = MID_STEP
    else:
        b_h = tl.load(p_h_dst, mask=mask_h, other=0.0).to(tl.float32)
        start_t = 0

    k_layer_base = k_buf_ptr + i_l * stride_k_layer + i_h * K
    v_layer_base = v_buf_ptr + i_l * stride_v_layer + i_hv * V
    a_layer_base = alpha_buf_ptr + i_l * stride_ab_layer + i_hv
    b_layer_base = beta_buf_ptr + i_l * stride_ab_layer + i_hv

    for t in range(start_t, accept_len):
        b_k = tl.load(k_layer_base + t * stride_k_t + o_k, mask=mask_k, other=0.0).to(
            tl.float32
        )
        b_v = tl.load(v_layer_base + t * stride_v_t + o_v, mask=mask_v, other=0.0).to(
            tl.float32
        )
        b_alpha = tl.load(a_layer_base + t * stride_ab_t).to(tl.float32)
        b_beta = tl.load(b_layer_base + t * stride_ab_t).to(tl.float32)

        b_h *= b_alpha
        b_v -= tl.sum(b_h * b_k[:, None], axis=0)
        b_v *= b_beta
        b_h += b_k[:, None] * b_v[None, :]

        if HAS_TRACK:
            if do_track & (t == track_step):
                p_h_track = (
                    temporal_ptr
                    + i_l * stride_t_layer
                    + track_slot * stride_t_slot
                    + i_hv * stride_t_hv
                    + o_v[None, :] * stride_t_v
                    + o_k[:, None]
                )
                tl.store(p_h_track, b_h.to(p_h_track.dtype.element_ty), mask=mask_h)

    tl.store(p_h_dst, b_h.to(p_h_dst.dtype.element_ty), mask=mask_h)


def commit_gdn_wide_verify(
    *,
    temporal: torch.Tensor,  # [num_layers, num_slots, HV, V, K]
    conv_states_list: Sequence[torch.Tensor],
    scratch: GDNWideVerifyScratch,
    state_batch_indices: torch.Tensor,  # [1]
    accept_lens: torch.Tensor,  # [1]
    last_correct_step_indices: torch.Tensor,  # [1]
    verify_width: int,
    mamba_track_indices: Optional[torch.Tensor] = None,
    mamba_steps_to_track: Optional[torch.Tensor] = None,
    null_block_id: int = -1,
) -> None:
    """Commit accepted GDN SSM + conv states after a bs=1 Wide Target Verify step."""
    from sglang.kernels.ops.mamba.mamba_state_scatter_triton import (
        fused_conv_window_scatter_with_mask,
    )

    assert state_batch_indices.numel() == 1, (
        f"GDN wide verify commit expects bs=1, got {state_batch_indices.numel()}"
    )
    assert temporal.stride(-1) == 1, (
        f"temporal last dim must be contiguous, got strides {temporal.stride()}"
    )
    num_layers, _, HV, V, K = temporal.shape
    assert num_layers == scratch.num_layers

    BK = triton.next_power_of_2(K)
    BV = min(triton.next_power_of_2(V), 32)
    has_final_state = bool(scratch.has_final_state)
    has_mid_ckpt = (
        bool(scratch.has_mid_ckpt)
        and verify_width > WIDE_VERIFY_MID_CHECKPOINT_STEP
        and verify_width % WIDE_VERIFY_MID_CHECKPOINT_STEP == 0
    )
    has_track = (
        mamba_track_indices is not None and mamba_steps_to_track is not None
    )
    dummy_track = state_batch_indices

    grid = (triton.cdiv(V, BV), num_layers, HV)
    _commit_gdn_wide_verify_kernel[grid](
        temporal,
        scratch.state_buf,
        scratch.k_buf,
        scratch.v_buf,
        scratch.alpha_buf,
        scratch.beta_buf,
        state_batch_indices,
        accept_lens,
        mamba_track_indices if has_track else dummy_track,
        mamba_steps_to_track if has_track else dummy_track,
        stride_t_layer=temporal.stride(0),
        stride_t_slot=temporal.stride(1),
        stride_t_hv=temporal.stride(2),
        stride_t_v=temporal.stride(3),
        stride_sb_slot=scratch.state_buf.stride(0),
        stride_k_layer=scratch.k_buf.stride(0),
        stride_k_t=scratch.k_buf.stride(1),
        stride_v_layer=scratch.v_buf.stride(0),
        stride_v_t=scratch.v_buf.stride(1),
        stride_ab_layer=scratch.alpha_buf.stride(0),
        stride_ab_t=scratch.alpha_buf.stride(1),
        NUM_LAYERS=num_layers,
        H=scratch.num_k_heads,
        HV=HV,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        VERIFY_WIDTH=int(verify_width),
        HAS_FINAL_STATE=has_final_state,
        HAS_MID_CKPT=has_mid_ckpt,
        MID_STEP=WIDE_VERIFY_MID_CHECKPOINT_STEP,
        HAS_TRACK=has_track,
        NULL_BLOCK_ID=null_block_id,
        num_warps=1,
        num_stages=2,
    )

    # Commit accepted conv1d window (+ optional radix checkpoint window).
    conv_states = conv_states_list[0]
    fused_conv_window_scatter_with_mask(
        conv_states,
        scratch.conv_view,
        state_batch_indices,
        last_correct_step_indices,
        None,
    )
    if has_track:
        fused_conv_window_scatter_with_mask(
            conv_states,
            scratch.conv_view,
            mamba_track_indices,
            mamba_steps_to_track,
            None,
        )


@triton.jit
def _gdn_wide_verify_conv1d_kernel(
    x_ptr,  # [K, dim] raw pre-conv mixed_qkv
    conv_state_ptr,  # [num_slots, dim, 3] read-only initial state
    weight_ptr,  # [dim, 4]
    bias_ptr,  # [dim] (unused if not HAS_BIAS)
    conv_phys_ptr,  # [K_max + 2, dim] deduplicated window destination for this layer
    out_ptr,  # [K, dim] post-conv output
    state_indices_ptr,  # [1] int32/int64 slot
    K,
    DIM,
    stride_x_t,
    stride_x_d,
    stride_cs_slot,
    stride_cs_d,
    stride_cs_w,
    stride_w_d,
    stride_w_k,
    stride_phys_t,
    stride_out_t,
    HAS_BIAS: tl.constexpr,
    SILU_ACTIVATION: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid_d = tl.program_id(0)
    pid_t = tl.program_id(1)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    mask_d = offs_d < DIM
    mask_t = offs_t < K

    slot = tl.load(state_indices_ptr).to(tl.int64)
    valid_slot = slot > NULL_BLOCK_ID

    # Load 3 initial conv state columns for this channel tile (read-only).
    cs_base = conv_state_ptr + tl.where(valid_slot, slot, 0) * stride_cs_slot + offs_d * stride_cs_d
    s0 = tl.load(cs_base + 0 * stride_cs_w, mask=mask_d & valid_slot, other=0.0)
    s1 = tl.load(cs_base + 1 * stride_cs_w, mask=mask_d & valid_slot, other=0.0)
    s2 = tl.load(cs_base + 2 * stride_cs_w, mask=mask_d & valid_slot, other=0.0)

    # First time tile writes the 2 prefix history rows [s1, s2] into conv_phys[0..1].
    if pid_t == 0:
        tl.store(conv_phys_ptr + 0 * stride_phys_t + offs_d, s1, mask=mask_d)
        tl.store(conv_phys_ptr + 1 * stride_phys_t + offs_d, s2, mask=mask_d)

    # Load weights [4, BLOCK_D]
    w_base = weight_ptr + offs_d * stride_w_d
    w0 = tl.load(w_base + 0 * stride_w_k, mask=mask_d, other=0.0).to(tl.float32)
    w1 = tl.load(w_base + 1 * stride_w_k, mask=mask_d, other=0.0).to(tl.float32)
    w2 = tl.load(w_base + 2 * stride_w_k, mask=mask_d, other=0.0).to(tl.float32)
    w3 = tl.load(w_base + 3 * stride_w_k, mask=mask_d, other=0.0).to(tl.float32)
    if HAS_BIAS:
        b_val = tl.load(bias_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    else:
        b_val = tl.zeros([BLOCK_D], dtype=tl.float32)

    s0_f = s0.to(tl.float32)
    s1_f = s1.to(tl.float32)
    s2_f = s2.to(tl.float32)

    # Process each token in this BLOCK_T tile with coalesced loads along BLOCK_D.
    # For t >= 0, u(t) = x[t, d]; for t == -3/-2/-1, u(t) = s0/s1/s2.
    # Load x[t_start - 3 .. t_start + BLOCK_T - 1] cleanly.
    t_start = pid_t * BLOCK_T
    for dt in tl.static_range(BLOCK_T):
        t = t_start + dt
        if t < K:
            x_cur = tl.load(
                x_ptr + t * stride_x_t + offs_d * stride_x_d, mask=mask_d, other=0.0
            )
            # Write raw x[t] into conv_phys[t + 2] for exact rollback window.
            tl.store(
                conv_phys_ptr + (t + 2) * stride_phys_t + offs_d,
                x_cur,
                mask=mask_d,
            )
            u3 = x_cur.to(tl.float32)
            if t >= 1:
                u2 = tl.load(
                    x_ptr + (t - 1) * stride_x_t + offs_d * stride_x_d,
                    mask=mask_d,
                    other=0.0,
                ).to(tl.float32)
            else:
                u2 = s2_f
            if t >= 2:
                u1 = tl.load(
                    x_ptr + (t - 2) * stride_x_t + offs_d * stride_x_d,
                    mask=mask_d,
                    other=0.0,
                ).to(tl.float32)
            else:
                u1 = s1_f if t == 0 else s2_f
            if t >= 3:
                u0 = tl.load(
                    x_ptr + (t - 3) * stride_x_t + offs_d * stride_x_d,
                    mask=mask_d,
                    other=0.0,
                ).to(tl.float32)
            else:
                u0 = s0_f if t == 0 else (s1_f if t == 1 else s2_f)

            acc = b_val + u0 * w0 + u1 * w1 + u2 * w2 + u3 * w3
            if SILU_ACTIVATION:
                acc = acc * tl.sigmoid(acc)
            tl.store(
                out_ptr + t * stride_out_t + offs_d,
                acc.to(out_ptr.dtype.element_ty),
                mask=mask_d,
            )


def gdn_wide_verify_conv1d(
    *,
    mixed_qkv: torch.Tensor,  # [K, dim]
    conv_states: torch.Tensor,  # [num_slots, dim, 3]
    weight: torch.Tensor,  # [dim, 4]
    bias: Optional[torch.Tensor],
    activation: Optional[str],
    state_indices: torch.Tensor,  # [1]
    conv_phys_layer: torch.Tensor,  # [1, max_k + 2, dim]
    out: torch.Tensor,  # [K, dim]
    null_block_id: int = -1,
) -> torch.Tensor:
    """Parallel read-only causal conv1d + deduplicated rollback window store for bs=1 wide verify."""
    K, dim = mixed_qkv.shape
    assert weight.shape == (dim, 4), f"Expected kernel_width=4, got {weight.shape}"
    assert conv_states.shape[-1] == 3, f"Expected state_len=3, got {conv_states.shape}"
    phys_2d = conv_phys_layer[0]  # [max_k + 2, dim]
    BLOCK_D = 128
    BLOCK_T = 16 if K >= 32 else 8
    grid = (triton.cdiv(dim, BLOCK_D), triton.cdiv(K, BLOCK_T))
    silu = activation in ("silu", "swish", True)
    _gdn_wide_verify_conv1d_kernel[grid](
        mixed_qkv,
        conv_states,
        weight,
        bias if bias is not None else mixed_qkv,
        phys_2d,
        out,
        state_indices,
        K,
        dim,
        mixed_qkv.stride(0),
        mixed_qkv.stride(1),
        conv_states.stride(0),
        conv_states.stride(1),
        conv_states.stride(2),
        weight.stride(0),
        weight.stride(1),
        phys_2d.stride(0),
        out.stride(0),
        HAS_BIAS=bias is not None,
        SILU_ACTIVATION=silu,
        NULL_BLOCK_ID=null_block_id,
        BLOCK_D=BLOCK_D,
        BLOCK_T=BLOCK_T,
        num_warps=4,
        num_stages=2,
    )
    return out


def prewarm_gdn_wide_verify_commit(
    *,
    temporal: torch.Tensor,
    conv_states_list: Sequence[torch.Tensor],
    scratch: GDNWideVerifyScratch,
    verify_width: int,
) -> None:
    """Pre-compile & device-load wide commit Triton kernels on inert slot -1."""
    dev = temporal.device
    inert = torch.tensor([-1], dtype=torch.int64, device=dev)
    one = torch.tensor([1], dtype=torch.int64, device=dev)
    zero = torch.tensor([0], dtype=torch.int64, device=dev)
    for with_track in (False, True):
        commit_gdn_wide_verify(
            temporal=temporal,
            conv_states_list=conv_states_list,
            scratch=scratch,
            state_batch_indices=inert,
            accept_lens=one,
            last_correct_step_indices=zero,
            verify_width=int(verify_width),
            mamba_track_indices=inert if with_track else None,
            mamba_steps_to_track=inert if with_track else None,
            null_block_id=-1,
        )
