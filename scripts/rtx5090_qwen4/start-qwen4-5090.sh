#!/usr/bin/env bash
# RTX 5090 D (32 GB, SM120) SGLang recipe for Qwen4-35B-A3B-NVFP4 + DFlash2
# Untouched BF16 dense & multimodal weights + FP4 QSA KV + Wide ContextCopy (K=32/64/96)
set -euo pipefail

SGLANG_ROOT="${SGLANG_ROOT:-${HOME}/sglang}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.5}"
export PATH="${CUDA_HOME}/bin:${SGLANG_ROOT}/.venv/bin:${PATH}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export FLASHINFER_WORKSPACE_BASE="${FLASHINFER_WORKSPACE_BASE:-${SGLANG_ROOT}/cache}"
export MAX_JOBS="${MAX_JOBS:-4}"
export CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-4}"
export SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK="${SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK:-1}"
export SGLANG_DFLASH_ADAPTIVE_VERIFY_WIDTHS="${SGLANG_DFLASH_ADAPTIVE_VERIFY_WIDTHS:-4,8}"
export SGLANG_DFLASH_ADAPTIVE_VERIFY_MIN_BS="${SGLANG_DFLASH_ADAPTIVE_VERIFY_MIN_BS:-2}"
export SGLANG_DFLASH_WIDE_VERIFY_WIDTHS="${SGLANG_DFLASH_WIDE_VERIFY_WIDTHS:-32,64,96}"

PYTHON_BIN="${PYTHON_BIN:-${SGLANG_ROOT}/.venv/bin/python}"
MODEL_PATH="${MODEL_PATH:-${SGLANG_ROOT}/models/Qwen4-35B-A3B-NVFP4}"
DRAFT_MODEL_PATH="${DRAFT_MODEL_PATH:-${SGLANG_ROOT}/models/Qwen4-35B-A3B-Dflash2}"
TOKEN_MAP_PATH="${TOKEN_MAP_PATH:-${SGLANG_ROOT}/cache/token_maps/qwen4_en_zh_math_163k.pt}"

EXTRA_SPEC_ARGS=()
if [ -f "${TOKEN_MAP_PATH}" ]; then
    EXTRA_SPEC_ARGS+=(--speculative-token-map "${TOKEN_MAP_PATH}")
fi

# Ensure working directory does not shadow installed sglang package
cd /tmp

exec "${PYTHON_BIN}" -m sglang.launch_server \
    --model-path "${MODEL_PATH}" \
    --served-model-name "${SERVED_MODEL_NAME:-Qwen4-35B-A3B}" \
    --trust-remote-code \
    --tp 1 \
    --moe-runner-backend flashinfer_cutlass \
    --kv-cache-dtype fp4_e4m3_block16 \
    --qsa-indexer-dtype fp8_e4m3 \
    --linear-attn-prefill-backend flashinfer \
    --linear-attn-decode-backend flashinfer \
    --mamba-ssm-dtype bfloat16 \
    --mamba-radix-cache-strategy extra_buffer_lazy \
    --enable-linear-replayssm-spec \
    --ple-offload-embedding \
    --mem-fraction-static 0.90 \
    --max-total-tokens 32768 \
    --max-running-requests 12 \
    --max-mamba-cache-size 36 \
    --chunked-prefill-size 4096 \
    --cuda-graph-backend-prefill breakable \
    --cuda-graph-bs-prefill 128 192 256 \
    --speculative-algorithm DFLASH \
    --speculative-draft-model-path "${DRAFT_MODEL_PATH}" \
    --speculative-draft-attention-backend trtllm_mha \
    "${EXTRA_SPEC_ARGS[@]}" \
    --speculative-dflash-block-size 8 \
    --speculative-use-block-verification \
    --reasoning-parser auto \
    --tool-call-parser auto \
    --host "${HOST:-0.0.0.0}" \
    --port "${PORT:-30000}" \
    "$@"
