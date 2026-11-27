# llama.cpp

> [!WARNING]
> **This is Kyle Shepherd's personal fork** ([KyleAnthonyShepherd/llama.cpp](https://github.com/KyleAnthonyShepherd/llama.cpp)). This README describes branch `inkling2-mini`, which holds `master` (with `Ternary`) plus the Inkling 2 Mini port and the later work listed below. It is tuned for one laptop (RTX 3060 Laptop 6 GB on PCIe 4.0 x8, i9-11900H, 64 GB DDR4, Windows) and a home server (GTX 1660 Ti 6 GB, Ubuntu). The models it is tuned for: Qwen3.6-35B-A3B (daily driver), Inkling 2 Mini, Qwen3.5-4B, LFM3-VL and Ternary Bonsai 27B. It is not meant for upstream as a whole. Most features below are off unless their flag is given.

## How this branch differs from upstream

Layers, oldest first:

1. **Upstream** [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) `master` as of 2026-11-06 (`18ab62a8e`), merged in by the November sync (`PLAN-upstream-sync-2026-11.md`).
2. **PrismML** [PrismML-Eng/llama.cpp](https://github.com/PrismML-Eng/llama.cpp) branch `prism` (prism-v7): the low-bit formats Q1_0, PQ2_0 and PTQ1_0 with CPU, CUDA, HIP and Metal kernels, the Hadamard weight fold, K-cache mean centering (`--kv-mean-center`, `tools/kv-mean-center`), dspark drafter fixes, and their release CI. Their own notes are in the box below.
3. **Expert cache** from Miltos22's upstream PR [#26563](https://github.com/ggml-org/llama.cpp/pull/26563): keeps the hottest MoE experts in VRAM (`-ehs N` / `--expert-hot-s`, `-ehs -1` fits it automatically). This fork grew it into the "hot store" described below.
4. **This fork's own work**, listed next. The `PLAN-*.md` files at the root hold the design, the measurements and the decisions behind each change; the table rows name the plan to read.

### MoE models with the experts in RAM (the hot store)

The routed experts stay in host memory (mmap). The hottest ones live in VRAM slots, and the rest run on the CPU. Each MoE layer visit is a GPU split (attention, router, hot experts) and a CPU split (cold experts); the two results are added once per visit.

| What | Flags | Notes |
|---|---|---|
| hot store size, fitted to free VRAM with `-ehs -1` | `-ehs N`, `--ecf`, `-fitt MiB` | |
| how fast the heat forgets, and how often the slots re-sync | `--expert-heat-decay`, `--expert-sync N`, `--expert-hyst`, `--expert-dwell`, `--expert-heat-defer`, `--expert-heat-log-period` | Inkling: decay 0.98. Swaps run on a background thread |
| slots pooled across layers by visits per token (looped models get more for their repeated layers) | `--expert-pool auto\|layer\|shared` | `PLAN-inkling2-mini.md` 13, `PLAN-expert-shared-pool.md` |
| tier path: batches up to N tokens use the hot slots; larger ones upload whole expert tensors (op offload) | `--expert-tier-max-tokens N`, `--op-offload-min-batch N` (128 with the hot store) | `PLAN-ngram-mod-expert-cache.md`, `PLAN-qwen36-35b-moe.md` |
| prompt prefill: upload the next split's host experts one split ahead on a second stream; compute buffers sized for a small generation ubatch, grown for large batches | `-epf N`, `-ubg N` | 35B prompts ~1000 tok/s (was ~630 at `-ub 2048`); prefill is PCIe-bound here |
| **fetch lane**: for tier batches of 16+ tokens, the cold experts that cost the CPU more than the PCIe link are uploaded into hot slots (worker thread, own stream) and run on the GPU while the CPU computes the rest; rates fitted online; the hot set is put back when decode starts. Works from mmap | `--expert-fetch off\|auto\|N` (default off) | Qwen prompts of 44-250 tokens 1.3-1.9x, Inkling up to ~150 tokens 1.16-1.26x, decode within noise. `PLAN-fetch-lane.md`, `PLAN-open-threads-t1.md` |
| fewer host syncs per decode step: split inputs copied async on the device stream, one event per split, overlap of the GPU tail with the CPU split; small reads (heat, ids) gathered by one kernel; small downloads written by a kernel; per-split host work skipped when a graph is only replayed | | Inkling decode +3%, the download kernel +3% more on both models; `PLAN-host-overhead.md`, `PLAN-open-threads-t2.md` |
| **device launcher**: the GPU launches a head graph itself (device graph launch, tail launch) behind a wait on a host flag, so no host launch call sits between a CPU split and the next head | default on, env `GGML_SCHED_DEVLAUNCH=0` turns it off | Qwen +6-10%, Inkling +3-5% decode; needs `-rdc` for one small file (`ggml-cuda/devlaunch`). `PLAN-open-threads-t2.md` 7 |
| CPU cold-expert op (`GGML_OP_MUL_MAT_ID_COLD`), NVFP4 kernel that decodes a weight row once for two tokens (AVX-512 VBMI + VNNI path, AVX2 otherwise), fused CPU SiTU, host pages prefaulted at load | | AVX-512 kernel: Inkling decode +8-10%, the cold op is now memory-bound. `PLAN-nvfp4-cpu-kernel.md` |

Experiments measured and dropped (reports kept): L3 prefetch of the next layer's experts (`PLAN-l3-prefetch.md`), a host-flag doorbell / pre-queue (`PLAN-host-overhead.md` 7), one graph per token with spin nodes (WDDM stalls, `PLAN-open-threads-t2.md` 4), an L2 prefetch from SMT siblings and pinning the cold-op threads (`PLAN-open-threads-t3.md`), a zero-copy GPU share of the cold experts and fetch-and-keep across Inkling's loop passes (`PLAN-microbatch.md` notes). Open work: `PLAN-open-threads.md`, `PLAN-microbatch.md`.

### Context and KV cache

| What | Flags | Notes |
|---|---|---|
| KV cache that grows with the conversation, and shrinks back between requests | `--ctx-max N`, `--ctx-grow-factor`, `--ctx-grow-headroom` | start small with `-c 512`, grow up to `--ctx-max` |
| a per-request context budget, so an agent keeps room to wrap up | `--ctx-limit N`, request field `n_ctx_limit` | stop type `ctx_limit` |
| KV of the first N layers in host memory | `--kv-cpu-layers N` | `PLAN-kv-host-streaming.md` |
| KV layers spill to host memory when growth does not fit in VRAM, and come back when idle | `--kv-spill-margin` | placement uses real free VRAM, not the WDDM budget |
| SWA cache sized for the current ubatch and for the sequences that hold state (not window x every sequence id) | | `PLAN-inkling2-mini.md` 13, 17 |
| CPU flash attention decode for quantized KV, grouped by query head, AVX-512 VNNI for q8_0 | | |
| RAM slot store: named slot states in RAM, next to the disk ones | `--slot-ram-limit N`, `/slots` with `"store": "ram"` | used by the web UI's hats |
| prompt cache matches by text where the tokens differ | | a model can sample an unusual token split of a text (`.` + `\n\n` for `.\n\n`); the next request tokenizes it the usual way and missed the cache from there, a full re-prefill on hybrid models. The server now takes the cached tokens where the text is the same. Upstream issue [#11970](https://github.com/ggml-org/llama.cpp/issues/11970), unmerged PR [#12067](https://github.com/ggml-org/llama.cpp/pull/12067) |

### Speculative decoding

| What | Flags | Notes |
|---|---|---|
| draft width that follows the cost of cold experts | `--spec-adaptive-width` | `PLAN-adaptive-draft-width.md` |
| MTP drafts on a trimmed vocabulary (port of upstream [#30380](https://github.com/ggml-org/llama.cpp/pull/30380)) | `--spec-draft-vocab-dynamic N`, `--spec-draft-vocab-rank N` | `PLAN-qwen35-4b.md` |
| MTP draft chain on the device (no host round trip per draft token) | `--spec-draft-chain` | |
| draft context ubatch | `--spec-draft-ubatch N` | |
| DSpark block drafter (upstream #32016 / #32218) with a cap on drafter draws, and an adaptive pause | `--spec-draft-adapt F` (off: it loses here) | `PLAN-inkling2-mini.md` 12-13 |
| MMVQ vs MMQ per type and column count on sm_86 (the laptop's 3060 runs MMVQ ALU-bound at 3+ columns under its power cap) | env `GGML_CUDA_MMVQ_MAX_COLS` | `PLAN-qwen35-4b.md` 5 |
| MTP draft state kept in step across image and audio chunks, and across KV growth | | |

### Hydra heads (parallel continuations of one request)

| What | Flags | Notes |
|---|---|---|
| one shared root, N tails decoded together as one batch; heads part at near ties, each head can reflect; the web UI shows them as a group | `--hydra-heads N` (needs a unified KV cache, which it turns on) | `PLAN-hydra.md`, `PLAN-hydra-phase2.md`, `PLAN-parallel-pages.md` |

### Images (mmproj)

| What | Flags | Notes |
|---|---|---|
| encoder weights in host memory, compute buffers only while encoding | `--mmproj-weights-host`, `--mmproj-compute-lazy` | `PLAN-mmproj-lazy-vram.md` |
| an image encode borrows the KV cache's VRAM and gives it back; fails the request, not the server, when it does not fit | `--mmproj-vram-reserve`, `--mmproj-cpu-fallback` | `PLAN-adaptive-mmproj.md` |
| a run of images encoded in one go and decoded with the text between them as one batch | `--mtmd-pack` | page images ~2x, thumbnails ~3.9x; `PLAN-image-prefill.md` |

### Sampling and loops

| What | Flags | Notes |
|---|---|---|
| repetition penalties and DRY that skip the prompt, and pause inside tool calls | `--rep-skip-prompt`, `--rep-skip-tool-calls` | |
| stop when the output is one sequence repeated | `--repetition-stop N` | stop type `repetition` |
| **loop guard**: watches thinking and answer for a reply that goes in circles (word novelty: 6% or fewer of the last 300 words are new, after 600 words; exact lines: a line of 12+ tokens written 5 times), then closes it, adds a system note and opens a new reply. `reflect` mode lets the model judge the loop first, on a copy of its context parked in RAM. Safe with JSON-schema replies | `--loop-guard off\|log\|note\|reflect`, `--loop-guard-trace DIR`, request fields `loop_guard*` | needs a chat template that renders a late system message: `models/templates/*-loop-guard.jinja` (unsloth and heretic Qwen3.6-35B-A3B, Qwen3.5, LFM3-VL). Clients get `loop_guard` events in the stream. `PLAN-loop-guard.md`, `PLAN-loop-guard-json-schema.md` |
| a thinking switch for templates that ignore `enable_thinking` (Inkling 2): budget-0 ban of the start tag plus a parser grammar | `enable_thinking: false`, `reasoning_effort: "none"`, `--reasoning off` | `PLAN-inkling2-mini.md` 17 |

### Models this fork adds or extends

- **Inkling 2 Mini** (Thinking Machines, archs `inkling2` / `inkling2_loop`, vision `inkling2v`): looped middle layers, banded SWA attention with a gathered relative bias (`fattn-banded`, `fattn-rel`), unsloth's CUDA fusions (short-conv chain, depth mix, SiTU, clip rows, tanh-mul-add), the GPT-4o pre-tokenizer as a hand-written splitter (MSVC's `std::regex` ran out of stack), jinja `tojson(sort_keys=true)`, and a thinking-off template `models/templates/Inkling-2-Mini.jinja`. ~18 t/s decode with the experts in RAM. `PLAN-inkling2-mini.md`.
- **LFM3-VL**: the fork's graph-expand and `ssm_conv` (k = 7) gaps fixed; templates `LFM3*.jinja`.
- **Qwen3.5-4B / Qwen3.6-27B / Qwen3.6-35B-A3B**: tuning plans `PLAN-qwen35-4b*.md`, `PLAN-qwen36-27b.md`, `PLAN-qwen36-35b-moe.md`.
- **Ternary Bonsai 27B**: `examples/ternary-repack` (lossless PTQ1_0 to Q4_0 or PQ2_0 for the blocks that run on the CPU), faster PTQ1_0 mat-vec on NVIDIA, AVX-512 PQ2_0 dot, multi-threaded CONCAT and GET_ROWS. `PLAN-ternary-bonsai-27b.md`.

### Web UI (`tools/ui`)

- thinking and response prefill, per turn and as a default
- office files (docx, pptx, ...) attached through a server tool, missing-font warning, download of the saved file
- hats: a chat can wear a saved prompt cache (system prompt, tools and documents) restored from the RAM slot store
- hydra: start a hydra request and read its heads as a group
- loop guard: holds the split reply and the system note as separate messages, shows the reflection

### Other

- Windows shared builds export all llama symbols
- `examples/rs-rollback`: recurrent-state rollback checks for hybrid models

### Building and working on this fork

- Builds here use `build-cuda` (MSVC, CUDA, sm_86 on the laptop, `-DGGML_NATIVE=OFF` with AVX2 / FMA / F16C / AVX-512 / AVX-512 VNNI / VBMI on: MSVC's native detection does not turn VNNI on). The home server builds for sm_75 with `GGML_CUDA_NO_MMA`.
- The web UI is built from source only when Node 22 is on `PATH`; otherwise CMake embeds upstream's prebuilt UI and the fork's UI changes are missing.
- For agents: read `AGENTS.md` first (ASCII only, short plain comments, no commits or pushes without Kyle's OK for each one). Work in a git worktree, not in `I:\Kyle_Shepherd\opt-llama` (Kyle's server runs from its `build-cuda`). Tools and benchmark scripts live in `I:\Kyle_Shepherd\toolbag`, not in this repo. On the shared laptop, hold `toolbag/bench/inkling2/with_gpu_lock.sh` for every build and GPU run, and A/B in one process (`ab_inproc.sh`): per-process runs swing too much under the power limit.

---

> [!IMPORTANT]
> **This is the PrismML fork of llama.cpp**, the main line behind the [Bonsai](https://huggingface.co/collections/prism-ml/bonsai) models (branch `prism`, developed as `prism-v7`). It tracks current mainline llama.cpp and adds the fork's low-bit formats and runtime features on top.
>
> **New here? Start with the [Bonsai-demo](https://github.com/PrismML-Eng/Bonsai-demo) repo.** It downloads the right models and the correct prebuilt binaries for your hardware/backend automatically.
>
> **Which ternary model file to use:**
>
> - `*-PQ2_0.gguf` (fork group-128, ggml id 142): preferred on Metal, CUDA, HIP and CPU. About 6% smaller than group-64.
> - `*-Q2_0_g64.gguf` / 27B `*-Q2_g64.gguf` (official group-64, ggml id 42): runs on every backend here AND on mainline llama.cpp. If unsure, use this. Newer model releases name this file plain `*-Q2_0.gguf`.
> - `*-Q2_0.gguf` on OLDER model repos is the **deprecated legacy format** (group 128 stored as id 42). It does not load on these builds; the error tells you which file to get instead. If you must run it, use the frozen [`prism-v5`](https://github.com/PrismML-Eng/llama.cpp/tree/prism-v5) line and its final release [`prism-b9601`](https://github.com/PrismML-Eng/llama.cpp/releases/tag/prism-b9601-68faa14).
>
> **Speculative decoding (dspark)** is supported via mainline's draft-dspark plus fork patches. Drafters published for older model releases need a one-time conversion with `gguf-dspark-to-dflash` (see [SPECULATIVE.md](https://github.com/PrismML-Eng/Bonsai-demo/blob/main/SPECULATIVE.md) in Bonsai-demo); newer releases ship ready-to-use drafters.
>
> Do NOT build from `prism-v6` (stale mid-migration snapshot) and do NOT mix this fork's `ggml-*` libraries with a stock llama.cpp build.

---

![llama](https://raw.githubusercontent.com/ggml-org/llama.brand/refs/heads/master/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>LLM inference in C/C++</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Release](https://img.shields.io/github/v/release/ggml-org/llama.cpp?filter=v*&color=brightgreen)](https://github.com/ggml-org/llama.cpp/releases?q=tag:v0)
[![Nightly](https://img.shields.io/github/v/release/ggml-org/llama.cpp?label=nightly&filter=b*&color=orange)](https://github.com/ggml-org/llama.cpp/releases?q=b)
[![Server](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/server.yml?label=Server)](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml)
[![Docker](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/docker.yml?label=Docker)](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml)
[![Winget](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/winget.yml?label=Winget)](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml)

[ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/pulls?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Asanmai%20OR%20author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Athelittlefireman%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3AmasterFoad%20OR%20author%3Aallozaur%20OR%20author%3AAndreas-Krebbel%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Achaxu01%20OR%20author%3Alhez%20OR%20author%3AAlekseiNikiforovIBM%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming%20OR%20author%3Aynankani)%20sort%3Aupdated-desc) / [dev stats](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## Quick start

A few options to get `llama.cpp` installed on your machine:

```bash
# curl
curl -LsSf https://llama.app/install.sh | sh

# powershell
irm https://llama.app/install.ps1 | iex
```

- Visit https://llama.app and follow the instructions
- Run with Docker - see our [Docker documentation](docs/docker.md)
- Download pre-built binaries from the [releases page](https://github.com/ggml-org/llama.cpp/releases)
- Build from source by cloning this repository - check out [our build guide](docs/build.md)

Once installed:

```sh
# Download and run a model directly from Hugging Face
llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF

# Launch OpenAI-compatible API server
llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF
```

<table align="center">
    <tr>
        <td align="center" width=50%>
            <img width="1310" height="888" alt="VLM session with `llama cli`" src="https://github.com/user-attachments/assets/88726b48-1713-48aa-a525-95a02e78afc4" />
            <i>VLM session with <b>llama cli</b></i>
        </td>
        <td align="center">
            <img width="1392" height="958" alt="Built-in web UI against `llama serve` running Qwen 3.6" src="https://github.com/user-attachments/assets/b402f972-2e32-4def-8771-8d849f08cf2e" />
            <i>Built-in web UI against <b>llama serve</b></i>
        </td>
    </tr>
<table>

## Description

The main goal of `llama.cpp` is to enable LLM (and VLM) inference with minimal setup and state-of-the-art performance on
a wide range of hardware - locally and in the cloud.

- Plain C/C++ implementation without any dependencies
- Apple silicon is a first-class citizen - optimized via ARM NEON, Accelerate and Metal frameworks
- AVX, AVX2, AVX512 and AMX support for x86 architectures
- RVV, ZVFH, ZFH, ZICBOP and ZIHINTPAUSE support for RISC-V architectures
- 1.5-bit, 2-bit, 3-bit, 4-bit, 5-bit, 6-bit, and 8-bit integer quantization for faster inference and reduced memory use
- Custom CUDA kernels for running LLMs on NVIDIA GPUs (support for AMD GPUs via HIP and Moore Threads GPUs via MUSA)
- Vulkan and SYCL backend support
- CPU+GPU hybrid inference to partially accelerate models larger than the total VRAM capacity

The `llama.cpp` project is build on top of the [ggml](https://github.com/ggml-org/ggml) library.

## Supported backends

| Backend | Target devices |
| --- | --- |
| [BLAS](docs/build.md#blas-build) | All |
| [BLIS](docs/backend/BLIS.md) | All |
| [CANN](docs/build.md#cann) | Huawei Ascend NPU |
| [CUDA](docs/build.md#cuda) | Nvidia GPU |
| [HIP](docs/build.md#hip) | AMD GPU |
| [Hexagon](docs/backend/snapdragon/README.md) | Snapdragon |
| [IBM zDNN](docs/backend/zDNN.md) | IBM Z & LinuxONE |
| [MUSA](docs/build.md#musa) | Moore Threads GPU |
| [Metal](docs/build.md#metal-build) | Apple Silicon |
| [OpenCL](docs/backend/OPENCL.md) | Adreno GPU |
| [OpenVINO [In Progress]](docs/backend/OPENVINO.md) | Intel CPUs, GPUs, and NPUs |
| [RPC](https://github.com/ggml-org/llama.cpp/tree/master/tools/rpc) | All |
| [SYCL](docs/backend/SYCL.md) | Intel GPU |
| [VirtGPU](docs/backend/VirtGPU.md) | VirtGPU APIR |
| [Vulkan](docs/build.md#vulkan) | GPU |
| [WebGPU](docs/build.md#webgpu) | All |
| [ZenDNN](docs/build.md#zendnn) | AMD CPU |

## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [GBNF grammars](grammars/README.md)

#### Development

- [How to build](docs/build.md)
- [Running on Docker](docs/docker.md)
- [Build on Android](docs/android.md)
- [Multi-GPU usage](docs/multi-gpu.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [XCFramework](docs/xcframework.md)
- [Completions](docs/completions.md)
- [Models](docs/models.md)
- [Release process](docs/release.md)

## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches in the `llama.cpp` repo and merge PRs into the `master` branch
- Any help with managing issues, PRs and projects is very appreciated!
- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server, used by `llama-server` - MIT license
- [nothings/stb](https://github.com/nothings/stb) - Single-header image format decoder, used by multimodal subsystem - Public domain
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++ - Public domain
