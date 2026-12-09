"""GPU unit tests for WideContextCopyEngine and fused DFlashGroupedConv Triton op."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from sglang.srt.speculative.dflash_triton_ops import dflash_conv_finish_add_rmsnorm
from sglang.srt.speculative.wide_context_copy import (
    WideContextCopyEngine,
    parse_wide_verify_widths,
)


def _make_req(rid: str, slot: int, prompt_ids: list[int], kv_alloc: int = 4096, max_new: int = 512):
    return SimpleNamespace(
        rid=rid,
        req_pool_idx=slot,
        origin_input_ids=prompt_ids,
        output_ids=[],
        kv=SimpleNamespace(
            req_pool_idx=slot,
            kv_allocated_len=kv_alloc,
            kv_committed_len=len(prompt_ids),
        ),
        sampling_params=SimpleNamespace(max_new_tokens=max_new),
    )


def test_parse_wide_verify_widths(monkeypatch):
    monkeypatch.setenv("SGLANG_DFLASH_WIDE_VERIFY_WIDTHS", "32,64,96")
    assert parse_wide_verify_widths(block_size=8) == (32, 64, 96)

    monkeypatch.setenv("SGLANG_DFLASH_WIDE_VERIFY_WIDTHS", "off")
    assert parse_wide_verify_widths(block_size=8) == ()

    monkeypatch.setenv("SGLANG_DFLASH_WIDE_VERIFY_WIDTHS", "4,8,16,256,bad,64")
    assert parse_wide_verify_widths(block_size=8) == (16, 64)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_dflash_conv_finish_add_rmsnorm_parity():
    device = torch.device("cuda")
    torch.manual_seed(0)
    bs, block_size, hidden_size, taps, group_size = 2, 8, 2048, 2, 16
    num_tokens = bs * block_size
    num_groups = hidden_size // group_size
    eps = 1e-6

    x = torch.randn((num_tokens, hidden_size), dtype=torch.bfloat16, device=device)
    delta = torch.randn((num_tokens, taps, num_groups), dtype=torch.bfloat16, device=device) * 0.1
    base = torch.randn((taps, hidden_size), dtype=torch.bfloat16, device=device) * 0.1
    residual = torch.randn((num_tokens, hidden_size), dtype=torch.bfloat16, device=device)
    norm_w = torch.randn((hidden_size,), dtype=torch.bfloat16, device=device)

    out_norm, out_res = dflash_conv_finish_add_rmsnorm(
        x, delta, base, residual, norm_w, eps,
        block_size=block_size, group_size=group_size, taps=taps,
    )

    # Reference computation matching BF16 finish() -> residual add -> FP32 RMSNorm
    x_3d = x.view(bs, block_size, hidden_size).float()
    d_4d = delta.view(bs, block_size, taps, num_groups).repeat_interleave(group_size, dim=-1).float()
    b_f = base.float()
    conv = (b_f[0] + d_4d[:, :, 0]) * x_3d
    for tap in range(1, taps):
        shifted = torch.zeros_like(x_3d)
        shifted[:, tap:] = x_3d[:, :-tap]
        conv = conv + (b_f[tap] + d_4d[:, :, tap]) * shifted
    conv_bf16 = conv.to(torch.bfloat16).view(num_tokens, hidden_size)
    ref_res = (residual.float() + conv_bf16.float()).to(torch.bfloat16)
    inv_rms = torch.rsqrt(ref_res.float().pow(2).mean(dim=-1, keepdim=True) + eps)
    ref_norm = (ref_res.float() * inv_rms * norm_w.float()).to(torch.bfloat16)

    torch.testing.assert_close(out_res, ref_res, atol=0.0, rtol=0.0)
    torch.testing.assert_close(out_norm, ref_norm, atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_wide_context_copy_prompt_ramp_and_clamping():
    device = torch.device("cuda")
    block_size = 8
    wide_widths = (32, 64, 96)
    engine = WideContextCopyEngine(
        max_slots=4,
        block_size=block_size,
        device=device,
        wide_widths=wide_widths,
        max_hist_len=2048,
    )
    engine.warmup(wide_widths)

    # Build a prompt containing a unique 200-token span (tokens 1000..1199)
    prompt = list(range(100, 120)) + list(range(1000, 1200)) + list(range(200, 220))
    req = _make_req("r1", slot=1, prompt_ids=prompt, kv_alloc=2048, max_new=512)
    req_pool = torch.tensor([1], dtype=torch.int64, device=device)
    engine.seed_prefill(req_pool, [req])

    # Multi-request guard: choose_step_plan must always return 0 for bs > 1
    req2 = _make_req("r2", slot=2, prompt_ids=prompt)
    assert engine.choose_step_plan([req, req2], available_wide_widths=wide_widths) == 0

    # Step 1 & 2 after prefill stay at normal K=8 (warmup guard)
    assert engine.choose_step_plan([req], available_wide_widths=wide_widths) == 0
    # Simulate emitting tokens 1000..1015 (matching prompt span) via K=8 commits
    for step_base in (1000, 1008):
        anchor = torch.tensor([step_base], dtype=torch.int64, device=device)
        out_toks = torch.tensor(
            [list(range(step_base + 1, step_base + 1 + block_size))],
            dtype=torch.int64,
            device=device,
        )
        clen = torch.tensor([block_size], dtype=torch.int32, device=device)
        # Run match_and_override on step 2 to confirm suffix override matches prompt
        if step_base == 1008:
            draft = torch.full((1, block_size), 99999, dtype=torch.int64, device=device)
            draft[0, 0] = 1008
            engine.match_and_override(req_pool_indices=req_pool, draft_tokens=draft)
            assert draft[0].tolist() == list(range(1008, 1016))
        engine.commit_decode(
            req_pool_indices=req_pool,
            anchor_tokens=anchor,
            out_tokens=out_toks,
            commit_lens=clen,
            verify_width=block_size,
            reqs=[req],
            has_wide_tiers=wide_widths,
        )
        torch.cuda.synchronize()
        if step_base == 1000:
            assert engine.choose_step_plan([req], available_wide_widths=wide_widths) == 0

    # Step 3 should escalate into wide verify (32/64/96)
    plan = engine.choose_step_plan([req], available_wide_widths=wide_widths)
    assert plan in wide_widths, f"Expected escalation into {wide_widths}, got {plan}"

    # Verify prepare_wide_draft_block populates exact continuation tokens, positions, and cache locs
    prefix_len = len(prompt) + 16
    req_to_token = torch.arange(4 * 2048, dtype=torch.int32, device=device).view(4, 2048)
    bonus = torch.tensor([1016], dtype=torch.int64, device=device)
    prefix_t = torch.tensor([prefix_len], dtype=torch.int32, device=device)
    draft_out = torch.empty((plan,), dtype=torch.int64, device=device)
    pos_out = torch.empty((plan,), dtype=torch.int64, device=device)
    loc_out = torch.empty((plan,), dtype=torch.int64, device=device)
    engine.prepare_wide_draft_block(
        req_pool_indices=req_pool,
        bonus_tokens=bonus,
        prefix_lens=prefix_t,
        req_to_token=req_to_token,
        draft_tokens_out=draft_out,
        positions_out=pos_out,
        cache_loc_out=loc_out,
        verify_width=plan,
    )
    torch.cuda.synchronize()
    assert draft_out.tolist() == list(range(1016, 1016 + plan))
    assert pos_out.tolist() == list(range(prefix_len, prefix_len + plan))
    assert loc_out.tolist() == req_to_token[1, prefix_len : prefix_len + plan].tolist()

    # Mismatch commit (commit_len=1 < plan) must immediately drop back to normal mode (0)
    bad_out = torch.full((1, plan), 77777, dtype=torch.int64, device=device)
    engine.commit_decode(
        req_pool_indices=req_pool,
        anchor_tokens=bonus,
        out_tokens=bad_out,
        commit_lens=torch.tensor([1], dtype=torch.int32, device=device),
        verify_width=plan,
        reqs=[req],
        has_wide_tiers=wide_widths,
    )
    torch.cuda.synchronize()
    assert engine.choose_step_plan([req], available_wide_widths=wide_widths) == 0
