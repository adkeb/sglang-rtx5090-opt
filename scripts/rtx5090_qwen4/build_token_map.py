#!/usr/bin/env python3
"""Build a 163,840-token EN+ZH+Code+Math hot-token map for Qwen4 DFlash2 draft lm_head pruning."""

from __future__ import annotations

import argparse
from pathlib import Path
import torch
from transformers import AutoTokenizer


def is_cjk_or_math(text: str) -> bool:
    for ch in text:
        cp = ord(ch)
        if (
            0x4E00 <= cp <= 0x9FFF  # CJK Unified Ideographs
            or 0x3400 <= cp <= 0x4DBF  # CJK Extension A
            or 0x3000 <= cp <= 0x303F  # CJK Symbols and Punctuation
            or 0xFF00 <= cp <= 0xFFEF  # Halfwidth/Fullwidth Forms
            or 0x0370 <= cp <= 0x03FF  # Greek
            or 0x2000 <= cp <= 0x27BF  # General Punct, Superscripts, Arrows, Math Ops, Box Drawing
        ):
            return True
    return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True, help="Path to Qwen4-35B-A3B-NVFP4 checkpoint")
    ap.add_argument("--output", required=True, help="Output .pt file path")
    ap.add_argument("--size", type=int, default=163840, help="Target hot-vocab size (multiple of 128)")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    vocab_size = len(tok)
    selected: set[int] = set()

    # 1. Keep all byte tokens (0..255) and special tokens
    selected.update(range(min(256, vocab_size)))
    selected.update(i for i in tok.all_special_ids if 0 <= i < vocab_size)

    # 2. Keep all CJK, CJK punctuation, Greek, math symbols, arrows, and box-drawing tokens
    ascii_candidates: list[int] = []
    for tid in range(vocab_size):
        if tid in selected:
            continue
        piece = tok.decode([tid], skip_special_tokens=False)
        if is_cjk_or_math(piece):
            selected.add(tid)
        elif piece and all(ord(c) < 128 for c in piece):
            ascii_candidates.append(tid)

    # 3. Fill remaining budget up to target size with lowest-id (highest BPE frequency) ASCII/code tokens, then general tokens
    for tid in ascii_candidates:
        if len(selected) >= args.size:
            break
        selected.add(tid)
    if len(selected) < args.size:
        for tid in range(vocab_size):
            if len(selected) >= args.size:
                break
            selected.add(tid)

    ids = torch.tensor(sorted(selected)[: args.size], dtype=torch.int32)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ids, out)
    print(f"Saved {len(ids)} hot token IDs (out of {vocab_size}) to {out}")


if __name__ == "__main__":
    main()
