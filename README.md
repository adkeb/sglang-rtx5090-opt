<h1 align="center">SGLang — RTX 5090 D (SM120) 100%-Lossless Qwen4 Optimization Fork</h1>
<p align="center">
  <b>Pushing untouched BF16-dense + NVFP4-MoE <code>Qwen4-35B-A3B-NVFP4</code> + <code>DFlash2</code> to RTX 5090 D (32 GB) silicon limits</b><br>
  <b>6,017 tok/s</b> lossless Wide ContextCopy · <b>28,881 tok/s</b> cold prefill · <b>98.5–99.0%</b> steady GPU active · <b>1,852 tok/s</b> <code>c=12</code> concurrency
</p>

<p align="center">
  <img src="https://img.shields.io/badge/license-Apache%202.0-blue" alt="License">
  <img src="https://img.shields.io/badge/upstream-sgl--project%2Fsglang%20PR%20%2355182%20(87c7111d)-lightgrey" alt="Upstream Base">
  <img src="https://img.shields.io/badge/GPU-RTX%205090%20D%20(SM120%2032GB)-76B900?logo=nvidia" alt="RTX 5090 D">
  <img src="https://img.shields.io/badge/precision-100%25%20Lossless%20(Untouched%20BF16%20Dense)-brightgreen" alt="Lossless">
  <img src="https://img.shields.io/badge/parity-7%2F7%20PASS%20%26%20EXACT-brightgreen" alt="Parity">
</p>

<p align="center">
  <a href="#rtx-5090-d-sm120-lossless-optimization-highlights">Optimization Results</a> ·
  <a href="#technical-breakdown-waves-14">Technical Breakdown</a> ·
  <a href="#rtx-5090-d-quickstart">Quickstart</a> ·
  <a href="#contributors">Contributors</a> ·
  <a href="https://github.com/adkeb/sglang-rtx5090-opt/compare/upstream-pr55182...main">Full Diff vs Upstream</a> ·
  <a href="#sglangtop">Upstream SGLang Docs</a>
</p>

---

## RTX 5090 D (SM120) Lossless Optimization Highlights

This repository is an independent **RTX 5090 D (Blackwell SM120, 32 GB GDDR7 @ 1,792 GB/s)** performance-engineering fork of [`sgl-project/sglang`](https://github.com/sgl-project/sglang), branched from exact upstream Qwen4 Day-0 PR [`#55182`](https://github.com/sgl-project/sglang/pull/55182) (`upstream-pr55182`, commit `87c7111d`).

Every optimization on `main` is **100% lossless on target model weights** — all dense BF16 projections (`GDN`, `QSA`, `Hyper-Connections`, `Shared Expert`, `lm_head`) and multimodal weights remain **completely untouched**, while pushing silicon efficiency to **98.5–99.0% steady GPU active** (`100.0%` on prefill & concurrent batches, up to `552 W` TDP, **0 blocking `cudaStreamSynchronize`/step** down from `7`).

Tested on **Native Ubuntu 26.04 LTS**, **NVIDIA RTX 5090 D (32,607 MiB)**, Driver `620.73.04`, CUDA `13.5`, PyTorch `2.14.1+cu130`, FlashInfer `0.7.6.post1`, Ryzen 9 9950X3D (45 GiB RAM), running **`Qwen4-35B-A3B-NVFP4` + `Qwen4-35B-A3B-Dflash2`** with `--ple-offload-embedding`.

### Headline Benchmarks: Upstream PR `#55182` (`87c7111d`) → This Fork (`main`, `wave4-lossless-verified`)

| Dimension | Workload / Metric | Upstream PR `#55182` (`87c7111d`) | Wave-3 (`K=8` cap) | **This Fork (`main`, 100% Lossless)** | Speedup vs Upstream |
|---|---|---:|---:|---:|---:|
| **Agentic Big Edit** | 440-line Python edit (3,503 tok, AST + exact edit) | — | `938.1 tok/s` (`al=6.59`) | **`6,017.4 tok/s`** (`al=77.84`, **`EXACT`**) | **`6.41×`** vs `K=8` |
| **Agentic Med Edit** | Targeted Python edit (1,907 tok, AST + exact edit) | — | `903.7 tok/s` (`al=6.42`) | **`3,030.4 tok/s`** (`al=29.73`, **`EXACT`**) | **`3.35×`** vs `K=8` |
| **Raw Decode (`--spec 0`)** | Single-token decode floor (no speculation) | `195.4 tok/s` (`5.12 ms`) | `242.8 tok/s` (`4.12 ms`) | **`242.8 tok/s`** (`98.99%` GPU active) | **`+24.3%`** (`85%` BW roof) |
| **DFlash2 Thinking** | Math CoT (`reasoning_parser=qwen4`) | `561.1 tok/s` (`TTFT 50.6ms`) | `674.1 tok/s` (`20.1ms`) | **`674.4 tok/s`** (`TTFT 20.1 ms`) | **`+20.2%` / `2.5×` TTFT** |
| **DFlash2 JSON** | Strict structured JSON output | `436.3 tok/s` (`TTFT 50.3ms`) | `608.5 tok/s` (`19.6ms`) | **`608.9 tok/s`** (`TTFT 19.6 ms`) | **`+39.6%` / `2.6×` TTFT** |
| **DFlash2 Conv / Prose** | Bilingual dialogue / Chinese long prose | `339.0 / 254.1 tok/s` | `426.0 / 314.4 tok/s` | **`426.1 / 314.2 tok/s`** (`TTFT ~20ms`) | **`+25.7% / +23.7%`** |
| **DFlash2 Code Edit** | Multi-bug Python fix (AST verified) | `488.4 tok/s` (`TTFT 149ms`) | `562.6 tok/s` (`82.4ms`) | **`586.4–595.5 tok/s`** (`TTFT 82 ms`) | **`+20–22%` / `1.8×` TTFT** |
| **Cold Prefill (`4K / 16K`)** | Uncached `pp4k` / `pp16k` (dflash / raw) | `18,884 / 18,662 tok/s` | `28,477 / 28,104 tok/s` | **`28,645 / 28,150 tok/s`** (raw **`28.9K`**) | **`+51.7% / +50.8%`** |
| **8K Prefix Cache Turn-2** | 8,150-tok cached prefix + 155 new tok | `440.6 → 57.0 ms` (`7.7×`) | `286.6 → 30.2 ms` | **`286.6 → 29.4–30.2 ms`** (raw **`25.6 ms`**) | **`14.6–17.2×`** vs base T1 |
| **Concurrency (`c=4`)** | 4 simultaneous requests (agg tok/s / tail TTFT) | `417.5` (`1,301 ms` tail) | `977.5` (`88 ms` tail) | **`988.4 tok/s`** (`88 ms` tail) | **`2.37×` / `14.8×` tail** |
| **Concurrency (`c=8`)** | 8 simultaneous requests (agg tok/s / tail TTFT) | `433.4` (`3,713 ms` tail) | `1,514.3` (`80 ms` tail) | **`1,520.1 tok/s`** (`80 ms` tail) | **`3.51×` / `46.4×` tail** |
| **Concurrency (`c=12`)** | 12 simultaneous requests (`max_running_requests`) | Capped at `2` | `1,852.3` (`100 ms` tail) | **`1,840.2–1,857.9 tok/s`** (`100 ms` tail) | **`4.27×` cap (`6×` slots)** |
| **Silicon Active Efficiency** | `nsys --cuda-graph-trace=node` steady-state | `87.0%` (`7` syncs/step) | `98.5%` (`0` syncs/step) | **`98.5–99.0%` decode / `100%` prefill+batch** | **Zero host sync stalls** |

---

## Technical Breakdown (Waves 1–4)

1. **Wave-1 (`wave1-verified`) — SM120 Decode Fusion, Zero-D2H SWA & Host PLE THP**:
   - Integrated SM120 PDL BF16 GEMV (`#55372`), low-M NVFP4 Marlin MoE (`#55373`), SM120 Hyper-Connection mix/boundary fusion (`#55375`, `#55378`), fixed hardcoded `_QWEN4_HIDDEN_SIZE=2560` in `qwen4_gate.py` (`#55858`), and enabled x86_64 `2 MiB` THP (`MADV_HUGEPAGE`) for the 19 GiB pinned PLE table (`#51065` adapted — `0.655 ms` for 4K tokens).
   - Fixed `flashinfer_backend.py` DFlash2 all-SWA path (killed **6/7 blocking D2H syncs/step**), QSA zero-sync `max_q` + dense causal SDPA fast-path, fused `6 → 1` GDN prefill prep, PR `#55555` prompt-end Mamba checkpointing (`99.7%` 8K hit rate), and PR `#55374` / `#55462` DFlash2 hot-vocab + pre-captured aux draft-KV CUDA graphs.
2. **Wave-2 (`wave2-verified`) — Single-Copy Hybrid NVFP4 MoE, FP4 QSA KV & Zero-Sync `trtllm_mha`**:
   - Built custom SM120 low-M NVFP4 MoE kernel (`nvfp4_moe_cutlass_lowm_sm120`) directly reading canonical FlashInfer CUTLASS weights (zero extra VRAM) while routing `M > 32` prefill to AutoTuned W4A4 FP4 Tensor Cores (**`3.05×` MoE prefill**).
   - Enabled draft-only BF16 override on `fp4_e4m3_block16` target KV to unlock PR `#55960` SM120 FP4-pool QSA prefill (**`6.00×` QSA prefill**, `27.1 → 4.52 ms`).
   - Switched DFlash2 draft attention to `trtllm_mha` (`needs_cpu_seq_lens=False`), eliminating the last blocking `cudaStreamSynchronize` (`7 → 0` syncs/step) and unlocking `max_running_requests: 2 → 12` via ReplaySSM + `extra_buffer_lazy`.
3. **Wave-3 (`wave3-verified`) — Pareto W4A16/W4A4 Low-M MoE, Fused TC Prefill HC, Breakable Prefill Graphs & `D-cut`**:
   - Upgraded low-M CUTLASS MoE to exact W4A16 BF16-activation dequant for `M=2..8` (preserving full DFlash2 `accept_len`), zero-atomic 65-CTA low-M HC boundary, and fused Tensor-Core prefill HC boundary (`-7.41 ms` @ `pp4k`, `1,398 GB/s` DRAM + `84.2%` L2 hit).
   - Added breakable prefill CUDA graphs (`bs=128,192,256` -> short TTFT `19.6–20.8 ms`, 8K Turn-2 `25.6–30.2 ms`), FlashInfer GDN GCD checkpoints, SM120 ReplaySSM verify tiling, Marlin FP8 wide draft MLP `gate_up_proj` (`-120 MiB` VRAM), and SM120-calibrated training-free uniform adaptive verify width `D-cut` (`#55442`, `K={4,8}`).
4. **Wave-4 (`wave4-lossless-verified`) — 100%-Lossless Wide ContextCopy (`K=32/64/96`) & Fused GDN Conv1d Prefill**:
   - Built `WideContextCopyEngine` (`wide_context_copy.py`): full 32K prompt+generation GPU suffix matcher with O(1) cursor lock, fast prompt ramp (`8 → 64 → 96`), CoT guard, zero-draft-skip, and CUDA-graphed wide target verify (`K={32,64,96}`) backed by compact `84 MiB` GDN/QSA/PLE wide-verify scratch + `4.33×` parallel read-only Triton conv1d + zero-sync 30L FP32 rollback (`6,017 tok/s` `agentic_big`, `3,030 tok/s` `agentic_med`, **100% `PASS | EXACT`**).
   - Added bit-exact single-launch 2D-tiled `fused_gdn_conv1d_prefill_prepare` (`0` diffs across 7 test suites, `-2.92 ms` @ `pp4k`, `-10.9 ms` @ `pp16k`).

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

# 3. Launch the 100%-lossless RTX 5090 D server (port 30000)
bash scripts/rtx5090_qwen4/start-qwen4-5090.sh

# 4. Run the full 7-workload parity & steady-state benchmark gate
python scripts/rtx5090_qwen4/bench_gate.py --tag my_run --quick
```

---

## Contributors

- **[@adkeb](https://github.com/adkeb)**
- **[@Aiziyou918](https://github.com/Aiziyou918)** (`james.he918@gmail.com`)

Built on top of upstream [`sgl-project/sglang`](https://github.com/sgl-project/sglang) PR `#55182` and community SM120/Qwen4/DFlash2 work.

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
