<h1 align="center">SGLang — RTX 5090 D (SM120) Qwen4 Optimization Fork</h1>
<p align="center">
  <b>SM120 integration + custom kernel &amp; Wide ContextCopy engineering for <code>Qwen4-35B-A3B-NVFP4</code> + <code>DFlash2</code> on RTX 5090 D (32 GB)</b><br>
  <b>5,919 tok/s</b> verbatim-edit Wide ContextCopy · <b>28,645 tok/s</b> cold 4K prefill · <b>1,520 tok/s</b> <code>c=8</code> (<b>1,840</b> @ <code>c=12</code>) · <b>98.5%</b> steady GPU active time
</p>

<p align="center">
  <img src="https://img.shields.io/badge/license-Apache%202.0-blue" alt="License">
  <img src="https://img.shields.io/badge/upstream-sgl--project%2Fsglang%20PR%20%2355182%20(87c7111d)-lightgrey" alt="Upstream Base">
  <img src="https://img.shields.io/badge/GPU-RTX%205090%20D%20(SM120%2032GB)-76B900?logo=nvidia" alt="RTX 5090 D">
  <img src="https://img.shields.io/badge/weights-Untouched%20BF16%20Dense%20%2B%20NVFP4%20MoE-blue" alt="Weights">
  <img src="https://img.shields.io/badge/gate-7%2F7%20Struct%20PASS%20(2%2F2%20Edit%20EXACT)-brightgreen" alt="Gate">
</p>

<p align="center">
  <a href="#rtx-5090-d-sm120-optimization-results">Benchmark Results</a> ·
  <a href="#upstream-prs-vs-original-engineering">Upstream PRs vs Original Work</a> ·
  <a href="#rtx-5090-d-quickstart">Quickstart</a> ·
  <a href="#contributors">Contributors</a> ·
  <a href="https://github.com/adkeb/sglang-rtx5090-opt/compare/upstream-pr55182...main">Full Diff vs Upstream</a> ·
  <a href="#sglangtop">Upstream SGLang Docs</a>
</p>

---

## RTX 5090 D (SM120) Optimization Results

This repository is an **RTX 5090 D (Blackwell SM120, 32 GB GDDR7 @ 1,792 GB/s)** performance-engineering fork of [`sgl-project/sglang`](https://github.com/sgl-project/sglang), branched from upstream Qwen4 Day-0 PR [`#55182`](https://github.com/sgl-project/sglang/pull/55182) (`upstream-pr55182`, exact file snapshot of commit `87c7111d`).

**Precision & Verification Disclosure (Important):**
- All target dense BF16 weights (`GDN`, `QSA`, `Hyper-Connections`, `Shared Expert`, `lm_head`) and multimodal weights remain **untouched** (no post-hoc dense weight quantization).
- Target QSA KV cache uses `fp4_e4m3_block16` (while DFlash2 draft KV remains `bf16`), and routed NVFP4 MoE dispatches `W4A16` (BF16 activations) for `M=2..8` single-request verify and `W4A4` (FP4 activations) for `M=1`, `M=9..32`, and `M>32` prefill.
- Accordingly, **untouched dense weights ≠ bit-exact end-to-end token identity** against the BF16-KV/Marlin baseline: in the full 7-case `wave4_lossless` gate, all **7/7** workloads pass structural/AST/JSON/math validators (`PASS_STRUCT_WITH_DIFF`), the 2 wide-copy code-edit tasks (`agentic_med`, `agentic_big`) match their Wave-3 greedy string outputs **2/2 EXACT**, and the 5 general tasks exhibit minor BF16/FP4-KV tie-break wording differences with equivalent task accuracy.
- Hardware setup: **Native Ubuntu 26.04 LTS**, **NVIDIA RTX 5090 D (32,607 MiB)**, Driver `620.73.04`, CUDA `13.5`, PyTorch `2.14.1+cu130`, FlashInfer `0.7.6.post1`, Ryzen 9 9950X3D (45 GiB RAM), running **`Qwen4-35B-A3B-NVFP4` + `Qwen4-35B-A3B-Dflash2`** with `--ple-offload-embedding`.

### Single-Run Apples-to-Apples Benchmarks

To avoid splicing peaks across runs, the **`wave4_lossless` (DFlash2)** column below comes from a **single full 7-workload `bench_gate.py` run (`wave4_lossless`)** against the single **`baseline_dflash2`** run (`87c7111d`), and the **Raw (`--spec 0`)** table compares **`baseline_raw`** against **`wave3_raw`** (no core raw-decode kernel changed in Wave-4). All decode `tok/s` numbers exclude TTFT.

#### 1. Full DFlash2 Serving (`baseline_dflash2` → `wave4_lossless`, Single Unified Run)

| Workload / Metric | Upstream PR `#55182` (`baseline_dflash2`) | Wave-3 (`K=8` cap) | **`wave4_lossless` (Single Run)** | Apples-to-Apples Speedup |
|---|---:|---:|---:|---|
| **Parity Gate (`temp=0`)** | 5/5 baseline saved | 5/5 + 2/2 struct PASS | **7/7 struct PASS (2/2 edit EXACT)** | Minor tie-break diffs on 5 general tasks |
| **`dflash_conv` (bilingual)** | `339.0 tok/s` | `426.0 tok/s` | **`426.1 tok/s`** | **`+25.7%`** vs upstream |
| **`dflash_prose` (ZH long)** | `254.1 tok/s` | `314.4 tok/s` | **`314.2 tok/s`** | **`+23.6%`** vs upstream |
| **`dflash_thinking` (math CoT)** | `561.1 tok/s` | `674.1 tok/s` | **`674.4 tok/s`** | **`+20.2%`** vs upstream |
| **`dflash_json` (strict JSON)** | `436.3 tok/s` | `608.5 tok/s` | **`608.9 tok/s`** | **`+39.6%`** vs upstream |
| **`dflash_code_edit` (multi-bug fix)** | `488.4 tok/s` | `562.6 tok/s` | **`586.4 tok/s`** | **`+20.1%`** vs upstream |
| **Cold `pp4k` (4,093 tok)** | `18,883.6 tok/s` | `28,476.6 tok/s` | **`28,645.2 tok/s`** | **`+51.7%`** vs upstream |
| **Cold `pp16k` (16,383 tok)** | `18,661.5 tok/s` | `28,103.5 tok/s` | **`28,150.2 tok/s`** | **`+50.8%`** vs upstream |
| **8K Prefix Cache Turn-2 (warm vs warm)** | `56.98 ms` (`7.73×` own T1) | `30.17 ms` (`9.54×` own T1) | **`30.23 ms`** (`9.54×` own T1) | **`1.88×`** faster warm T2 vs upstream |
| **Concurrency `c=2` agg** | `466.2 tok/s` | `577.8 tok/s` | **`580.6 tok/s`** | **`+24.5%`** vs upstream |
| **Concurrency `c=4` agg** | `417.5 tok/s` (`max_req=2`) | `977.5 tok/s` (`max_req=12`) | **`988.4 tok/s`** (`max_req=12`) | **`2.37×`** vs upstream |
| **Concurrency `c=8` agg** | `433.4 tok/s` (`max_req=2`) | `1,514.3 tok/s` (`max_req=12`) | **`1,520.1 tok/s`** (`max_req=12`) | **`3.51×`** vs upstream |
| **Concurrency `c=12` agg** | *N/A (capped at `2`)* | `1,852.3 tok/s` | **`1,840.2 tok/s`** (`max_req=12`) | **Unlocked** (`6×` slot cap; no upstream `c=12`) |
| **Specialized Verbatim Edit: `agentic_med`** *(183-line edit, 1,907 tok)* | *Not measured* | `903.7 tok/s` (`al=6.42`) | **`2,926.3 tok/s`** (`al=27.64`, **EXACT**) | **`3.24×`** vs Wave-3 `K=8` cap<sup>1</sup> |
| **Specialized Verbatim Edit: `agentic_big`** *(368-line 1-line insert, 3,503 tok)* | *Not measured* | `938.1 tok/s` (`al=6.59`) | **`5,918.7 tok/s`** (`al=76.15`, **EXACT**) | **`6.31×`** vs Wave-3 `K=8` cap<sup>1</sup> |

<sup>1</sup> *Workload caveat*: `agentic_big` is a specialized verbatim-copy benchmark (368 lines formed by duplicating a 183-line module with renamed classes and inserting one log line verbatim), measuring decode-only `tok/s` (excluding TTFT); general non-verbatim code edits (`dflash_code_edit`) run at `586 tok/s` (`+20.1%`). A follow-up 2-task check (`wave4_lossless_clean`, adding fast prompt ramp + fused GDN conv1d prep) measured `agentic_med = 3,030.4 tok/s` and `agentic_big = 6,017.4 tok/s` (`2/2 EXACT`).

#### 2. Raw Decode & Prefill Floor (`--spec 0`: `baseline_raw` → `wave3_raw`)

| Metric (`--spec 0`) | `baseline_raw` (`87c7111d`) | `wave3_raw` | Speedup |
|---|---:|---:|---:|
| **`raw_decode` (M=1)** | `195.35 tok/s` (`5.12 ms`) | **`242.82 tok/s`** (`4.12 ms`) | **`+24.3%`** |
| **Cold `pp4k` / `pp16k`** | `18,934 / 18,805 tok/s` | **`28,881 / 28,402 tok/s`** | **`+52.5% / +51.0%`** |
| **8K Prefix Turn-2 (warm vs warm)** | `52.45 ms` | **`25.63 ms`** (`11.06×` own T1) | **`2.05×`** |
| **`c=2` agg** | `343.99 tok/s` | **`425.99 tok/s`** | **`+23.8%`** |

#### 3. Silicon Active Time (`nsys --cuda-graph-trace=node`, Wave-3 Steady-State)
- **Raw `--spec 0` steady decode**: **`98.99%` GPU active time** (`max_gap = 4.35 µs`).
- **DFlash2 `K=8` steady decode**: **`87.03% → 98.46%` GPU active time** (blocking `cudaStreamSynchronize`/step reduced **`7 → 1 → 0`**; `6` removed by our `flashinfer_backend.py` all-SWA fix, `1` by switching draft attention to upstream `trtllm_mha`).
- *Note*: GPU active time measures elimination of host/launch idle gaps, **not** 99% of peak Tensor Core FLOPs or peak GDDR7 bandwidth. In Wide ContextCopy mode (`bs=1` only), `WideContextCopyEngine` intentionally performs one lightweight `self._plan_event.synchronize()` (`~0.13 ms`) per active wide step to prevent wasted wide steps on mismatch.

---

## Upstream PRs vs Original Engineering

This fork is roughly **half upstream PR integration / adaptation (~38–42% text overlap across core `python/sglang/` LOC) and half secondary rewrites & original engineering**. We credit upstream PRs explicitly rather than presenting them as original work:

### 1. Integrated / Adapted Upstream `sgl-project/sglang` PRs
- **Decode / SM120 kernels**: `#55372` (`sm120_pdl_gemv` base & `unquant.py`), `#55373` (`nvfp4_moe_lowm_sm120` Marlin base & `fused_marlin_moe.py`), `#55375` (`hc_mix_sm120`), `#55378` (`hc_boundary_sm120` base), `#55858` (`qwen4_gate.py` hidden-size fix), `#51065` (THP pinned host PLE table adapted for x86_64 4 KiB pages in `qwen4_exp_ple_table.py`).
- **Prefill / Attention / Cache**: `#55960` (`qsa_sm120_fp4_prefill.cuh` — provides the `6×` FP4-pool QSA prefill kernel), `#56108` (`sparse_attn.py` FP4 view fix), `#55377` (`sparse_gqa_prefill_sm120` base), `#55555` (`mamba.py` prompt-end checkpointing).
- **Speculative / Existing Backends**: `#55374` (DFlash2 `--speculative-token-map` base), `#55462` (`dflash_aux_graph_runner` base), `#55442` (`dflash_adaptive_verify.py` D-cut controller, calibrated here for SM120), plus existing baseline backends (`--moe-runner-backend flashinfer_cutlass` for `3.05×` large-M prefill MoE, `--speculative-draft-attention-backend trtllm_mha`, and `--cuda-graph-backend-prefill breakable`).

### 2. Substantial Secondary Rewrites on Top of Upstream PRs
- **`nvfp4_moe_cutlass_lowm_sm120.{cuh,py}`** (`+1,510 LOC`): Custom SM120 low-M MoE kernel directly reading canonical FlashInfer CUTLASS weights (zero extra VRAM) with W4A4 (`M=1, 9..32`) and W4A16 BF16-activation (`M=2..8`) dispatch — enabling single-copy FlashInfer CUTLASS prefill (`3.05×` MoE prefill) without sacrificing decode speed or DFlash2 acceptance.
- **`hc_boundary_sm120.{cuh,py}`** (`+1,137 LOC`): Added zero-atomic low-M boundary norm/down kernels and fused Tensor-Core prefill combine/norm/gate + up/mix GEMM (`-7.41 ms` on `pp4k`, `1,398 GB/s` DRAM / `84.2%` L2 hit in `ncu`).
- **`sm120_pdl_gemv.cuh` / `sparse_gqa_prefill_sm120.cuh` / `nvfp4_moe_lowm_sm120.cuh`**: Added streaming `K={6144,8192,10240}` PDL GEMV, direct-paged `cp.async` BF16 QSA prefill, and M=1 Split-K Marlin MoE.
- **`dflash.py` / `dflash_aux_graph_runner.py` / `dflash_worker_v2.py`**: Added Marlin FP8 draft candidate head & wide draft MLP `gate_up_proj` (`-120 MiB` VRAM), `(bs, verify_width)` aux graph capture, and wide verify orchestration.

### 3. Net-New Original Engineering
- **`srt/speculative/wide_context_copy.py`** (`1,201 LOC`): Full 32K prompt+generation GPU suffix matcher (`WideContextCopyEngine`) with O(1) cursor lock, zero-draft-skip, fast prompt ramp, and CUDA-graphed `bs=1` wide target verify (`K={32,64,96}` in 32 GB tight-VRAM; code supports up to `128`).
- **`kernels/ops/attention/linear/gdn_wide_verify.py`** (`644 LOC`): Compact `84 MiB` CUDA-graph-safe GDN wide-verify scratch, `4.33×` parallel read-only Triton `conv1d`, and single-launch 30-layer FP32 delta-rule rollback + radix checkpoint commit (`ple_state_pool.py` & `kv_cache_configurator.py` wide-verify state & `qsa_ring_size=256` support).
- **`srt/layers/attention/linear/kernels/gdn_prefill_fused_prep.py`** (`567 LOC`): Single-launch 2D-tiled fused 4-tap causal conv1d + SiLU + QKV split + Q/K L2-norm + FP32 alpha/beta + `conv_states` update (`-2.92 ms` @ `pp4k`, `-10.9 ms` @ `pp16k` component timing).
- **`srt/layers/attention/flashinfer_backend.py` & `srt/mem_cache/kv_cache_dtype.py`**: All-SWA `has_full_attn=False` + `fast_prefill_plan` (killed 6/7 blocking D2H syncs/step) and draft-only BF16 override unlocking FP4 QSA target KV alongside BF16 DFlash2 draft KV.
- **`srt/speculative/dflash_triton_ops.py`**: Fused `DFlashGroupedConv.finish` + residual add + RMSNorm Triton kernel.

---

## RTX 5090 D Quickstart

```bash
# 1. Install editable into a Python 3.12 + CUDA 13.x venv (cap MAX_JOBS=4 on <=48 GiB RAM hosts)
export MAX_JOBS=4 CMAKE_BUILD_PARALLEL_LEVEL=4
pip install -e python --no-build-isolation

# 2. (Optional, recommended) Build the 163K bilingual EN+ZH+Code+Math DFlash2 hot-token map
python scripts/rtx5090_qwen4/build_token_map.py \
  --model-path ~/sglang/models/Qwen4-35B-A3B-NVFP4 \
  --output ~/sglang/cache/token_maps/qwen4_en_zh_math_163k.pt

# 3. Launch the RTX 5090 D server (port 30000; sets SGLANG_DFLASH_WIDE_VERIFY_WIDTHS=32,64,96)
bash scripts/rtx5090_qwen4/start-qwen4-5090.sh

# 4. Run unit tests for original Wave-4 modules (requires CUDA GPU)
pytest -v \
  test/registered/speculative/test_wide_context_copy.py \
  test/registered/kernels/ops/attention/test_gdn_wide_verify.py \
  test/registered/kernels/ops/attention/test_gdn_prefill_fused_prep.py

# 5. Run the 7-workload parity & steady-state benchmark gate
python scripts/rtx5090_qwen4/bench_gate.py --tag my_run --quick
```

---

## Contributors

- **[@adkeb](https://github.com/adkeb)**
- **[@Aiziyou918](https://github.com/Aiziyou918)** (`james.he918@gmail.com`)

Built on top of upstream [`sgl-project/sglang`](https://github.com/sgl-project/sglang) PR `#55182` and the upstream community PRs explicitly credited above.

---

# SGLang: Fast inference for LLMs and multimodal models

<p align="center" id="sglangtop">
<img src="https://raw.githubusercontent.com/sgl-project/sglang/main/assets/logo.png" alt="SGLang" width="400">
</p>

<p align="center">
  <a href="https://pypi.org/project/sglang/"><img src="https://img.shields.io/pypi/v/sglang?style=flat&amp;label=PyPI&amp;labelColor=555555&amp;color=orange" alt="PyPI version"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-green?style=flat&amp;labelColor=555555" alt="License: Apache 2.0"></a>
  <a href="https://pypistats.org/packages/sglang"><img src="https://img.shields.io/pypi/dm/sglang?style=flat&amp;label=Downloads&amp;labelColor=555555&amp;color=blue" alt="PyPI downloads per month"></a>
</p>

<p align="center">
  <a href="https://docs.sglang.io/">Docs</a> |
  <a href="https://cookbook.sglang.io/">Cookbook</a> |
  <a href="https://www.sglang.io/">Website</a> |
  <a href="https://lmsys.org/blog/">Blog</a> |
  <a href="https://slack.sglang.io/">Slack</a>
</p>

SGLang is an open-source inference framework for large language, vision-language, and diffusion models, optimized for agentic workloads, large-scale serving, and RL rollouts. [SGLang Diffusion](https://docs.sglang.io/docs/sglang-diffusion) is its built-in engine for image, video, audio, and action generation, included in this repository and the `sglang` Python package.

👋 Get started below, or meet the community at [SGLang Events](https://www.sglang.io/events), including meetups, developer meetings, workshops, and office hours.

> **[SGLang Summit 2026: Meet the builders of open AI](https://www.sglang.io/summit)**<br>
> **Our flagship annual gathering · November 12–13 · San Francisco**
>
> Go deep on inference, training, and AI hardware through technical talks, live demos, and hands-on workshops. Bring your deployment challenges and meet the engineers and researchers building the stack.

## Get Started

Pull the Docker image, which includes SGLang and its dependencies:

```bash
docker pull lmsysorg/sglang:latest
```

Alternatively, install SGLang in an activated Python environment with uv:

```bash
uv pip install --prerelease=allow sglang
```

Next, launch your model:

- [Quickstart](https://docs.sglang.io/docs/get-started/quickstart): Run your first model and send a request.
- [Cookbook](https://cookbook.sglang.io/): Choose your model and hardware to get a ready-to-run launch command.

## Supported Hardware

SGLang supports a wide range of GPUs, TPUs, NPUs, CPUs, and Apple Silicon platforms.

| Platform | Representative hardware |
| --- | --- |
| [NVIDIA](https://docs.sglang.io/docs/hardware-platforms/nvidia-gpus) | B200/B300/GB200/GB300; H100/H200/H800/H20; A100; RTX 30/40/50 series, RTX 6000 Ada / PRO 6000; DGX Spark, Jetson Orin |
| [AMD](https://docs.sglang.io/docs/hardware-platforms/amd_gpu) | Instinct MI300X, MI325X, MI350X, MI355X |
| [Google TPU](https://docs.sglang.io/docs/hardware-platforms/tpu) | v6e, v7; [SGLang-TorchTPU](https://github.com/sgl-project/sglang-torchtpu) / [SGL-JAX](https://github.com/sgl-project/sglang-jax) |
| Intel ([GPU](https://docs.sglang.io/docs/hardware-platforms/xpu) / [CPU](https://docs.sglang.io/docs/hardware-platforms/cpu_server)) | Arc / Arc Pro B-Series GPUs, Xeon CPUs |
| [Apple Silicon](https://docs.sglang.io/docs/hardware-platforms/apple_metal) | Macs via Metal / MLX |
| [Huawei Ascend](https://docs.sglang.io/docs/hardware-platforms/ascend-npus/getting-started/installation) | A2, A3, 950PR/DT NPUs |
| [Moore Threads](https://docs.sglang.io/docs/hardware-platforms/mthreads_gpu) | MTT S5000 GPUs |

Integrations in progress: AWS Trainium, [Alibaba T-Head PPU](https://github.com/sgl-project/sglang/issues/37519), [Cambricon MLU](https://github.com/sgl-project/sglang/pull/26898), Qualcomm QAIC, MetaX, Hygon HCU/DCU, Iluvatar CoreX, and more.

SGLang-TorchTPU brings the SGLang serving engine to Google TPUs through PyTorch, torch_tpu, and Pallas kernels. It supports LLM and vision-language serving on TPU7x (Ironwood), including tensor and expert parallelism across hosts. SGL-JAX provides the JAX-based TPU serving path.

See the [Cookbook](https://cookbook.sglang.io/) and platform guides for model compatibility and setup.

## SGL Ecosystem

| Area | Projects | Purpose |
| --- | --- | --- |
| Diffusion | [SGLang Diffusion](https://docs.sglang.io/docs/sglang-diffusion/installation) | Built into SGLang for image, video, audio, and action generation. |
| Audio | [SGLang Omni](https://github.com/sgl-project/sglang-omni) | Audio model serving for text-to-speech (TTS) and automatic speech recognition (ASR). |
| Speculative Decoding | [SpecForge](https://github.com/sgl-project/SpecForge) | Train draft models for speculative decoding and deploy them with SGLang. |
| RL and Post-Training | [Miles](https://github.com/radixark/miles), [slime](https://github.com/THUDM/slime), [AReaL](https://github.com/inclusionAI/AReaL), [Tunix](https://github.com/google/tunix), [verl](https://github.com/volcengine/verl) | Training frameworks that integrate SGLang for rollout generation. |
| Deployment and Orchestration | [RBG](https://github.com/sgl-project/rbg), [llm-d](https://llm-d.ai/docs/dev/operations/disaggregation/sglang), [Ray Serve](https://docs.ray.io/en/latest/serve/llm/user-guides/sglang.html), [NVIDIA Dynamo](https://docs.nvidia.com/dynamo/backends/sg-lang/reference-guide) | Deploy and scale SGLang inference services with routing, load balancing, and cluster orchestration. |
| Education | [Mini-SGLang](https://github.com/sgl-project/mini-sglang), [zero-to-sglang](https://github.com/datawhalechina/zero-to-sglang), [DeepLearning.AI course](https://www.deeplearning.ai/short-courses/efficient-inference-with-sglang-text-and-image-generation/) | Learn inference engine design and efficient text and image generation through code and hands-on courses. |

## Development and Contributing

Contributions are welcome, from bug fixes and documentation to model support and performance improvements.

### Development setup

Start from the `lmsysorg/sglang:dev` Docker image, which provides development tools and most dependencies. Clone or mount your SGLang checkout inside the container, then install it in editable mode from the repository root so tests use your local Python changes:

```bash
pip install -e "python"
```

In an activated virtual environment, you can use `uv pip install --prerelease=allow -e "python"` instead. See the [development guide](https://docs.sglang.io/docs/developer_guide/development_guide_using_docker) for container setup and testing.

### Contribute

1. Fork the repository and create a branch for your changes. For larger changes, discuss your proposal in a [GitHub issue](https://github.com/sgl-project/sglang/issues) or on [Slack](https://slack.sglang.io/).
2. Make your changes, run the relevant tests, and add regression coverage for fixes or new behavior. Run `pre-commit run --all-files` before submitting.
3. Open a pull request describing the change and how you tested it. Include benchmarks or accuracy evaluations when relevant.

See the [contributor guide](https://docs.sglang.io/docs/developer_guide/contribution_guide) for formatting, testing, and pull request instructions. Documentation contributors can start with the [docs guide](docs/README.md).

## Community and Sponsorship

SGLang is hosted by [LMSYS](https://lmsys.org/about/), a non-profit open-source organization.

- **Community discussions:** Join [Slack](https://slack.sglang.io/) for technical questions and development discussions.
- **Events:** Find meetups, workshops, and office hours on [SGLang Events](https://www.sglang.io/events).
- **Updates:** Follow [X](https://x.com/lmsysorg) and [LinkedIn](https://www.linkedin.com/company/sgl-project/) for project updates, and the [LMSYS Blog](https://lmsys.org/blog/) for release announcements and technical articles.
- **Project resources:** Explore the [documentation](https://docs.sglang.io/), [Cookbook](https://cookbook.sglang.io/), [roadmap](https://roadmap.sglang.io/), [release notes](https://github.com/sgl-project/sglang/releases), [issue tracker](https://github.com/sgl-project/sglang/issues), and [contributor guide](https://docs.sglang.io/docs/developer_guide/contribution_guide).
- **Contact Us:** For enterprise adoption and deployment, technical consulting, sponsorship, or partnership inquiries, please contact [sglang@lmsys.org](mailto:sglang@lmsys.org).
- **Contributor sponsorship:** Long-term active SGLang contributors are eligible for coding agent sponsorship, including Cursor, Claude Code, or OpenAI Codex. To apply, email [sglang@lmsys.org](mailto:sglang@lmsys.org) with links to your key commits or pull requests.

## Trusted by Industry and Research

SGLang serves production workloads across AI labs, cloud platforms, enterprises, and universities.

<img src="assets/adoption.png" alt="Organizations adopting SGLang" width="800">

## Acknowledgment
We learned the design and reused code from the following projects: [Guidance](https://github.com/guidance-ai/guidance), [vLLM](https://github.com/vllm-project/vllm), [LightLLM](https://github.com/ModelTC/lightllm), [FlashInfer](https://github.com/flashinfer-ai/flashinfer), [Outlines](https://github.com/outlines-dev/outlines), and [LMQL](https://github.com/eth-sri/lmql).
