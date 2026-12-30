# llama.cpp

> [!WARNING]
> **This is Kyle Shepherd's personal fork** ([KyleAnthonyShepherd/llama.cpp](https://github.com/KyleAnthonyShepherd/llama.cpp)). This README describes branch `master`. It is tuned for one laptop (RTX 3060 Laptop 6 GB on PCIe 4.0 x8, i9-11900H, 64 GB DDR4, Windows) and a home server (GTX 1660 Ti 6 GB, 32 GB, Ubuntu): MoE models much larger than VRAM, with the experts in system RAM. The models it is tuned for: Qwen3.6-35B-A3B (daily driver), Qwen4-35B-A3B, Gemma 4 26B-A4B, Inkling 2 Mini, Qwen3.5-4B, LFM3-VL and Ternary Bonsai 27B / 2.5. It is not meant for upstream as a whole. Most features below are off unless their flag is given, so a plain command line behaves like upstream.

## How this fork differs from upstream

Layers, oldest first:

1. **Upstream** [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) `master` as of 2026-12-19 (`055a5ff6d`, release `b13523`), merged in by the December sync. `PLAN-upstream-sync-2026-12.md` lists every conflict and how it was settled.
2. **PrismML** [PrismML-Eng/llama.cpp](https://github.com/PrismML-Eng/llama.cpp) branch `prism` (prism-v7): the low-bit formats Q1_0, PQ2_0 and PTQ1_0 with CPU, CUDA, HIP and Metal kernels, the Hadamard weight fold, K-cache mean centering (`--kv-mean-center`, `tools/kv-mean-center`), dspark drafter fixes, and their release CI. Their own notes are in the box below.
3. **Expert cache** from Miltos22's upstream PR [#26563](https://github.com/ggml-org/llama.cpp/pull/26563): keeps the hottest MoE experts in VRAM (`-ehs N` / `--expert-hot-s`, `-ehs -1` fits it automatically). This fork grew it into the "hot store" described below.
4. **This fork's own work**, listed next. The `PLAN-*.md` files at the root hold the design, the measurements and the decisions behind each change; the tables name the plan to read.

### What upstream now does itself

Some things the fork carried early are upstream now; the fork uses upstream's version of each:

- the PTQ1_0 type (same block layout and type id 143 as PrismML's; PQ2_0 stays fork-only)
- Inkling 2 (text and vision), DSpark, DFlash2 and LiliCorr drafters. The fork's own Inkling graph is gone: its banded attention and fused relative bias are replaced by upstream's indexed-bias flash attention. The fork adds only per-layer visit counts for the hot store
- rollback of recurrent (GDN) state by replay. The fork's snapshot ring and PrismML's raw-gate GDN fusion are dropped
- an MoE expert cache of its own (`--moe-cache-mib`, `--moe-cache-fit`). It and the fork's hot store (`-ehs`) exclude each other; pick one. `PLAN-moe-cache-merge.md` compares them
- the web UI moved to `ui/apps/chat`; the fork's UI changes moved with it

### MoE models with the experts in RAM (the hot store)

The routed experts stay in host memory (mmap). The hottest ones live in VRAM slots, and the rest run on the CPU. Each MoE layer visit is a GPU split (attention, router, hot experts) and a CPU split (cold experts); the two results are added once per visit.

| What | Flags | Notes |
|---|---|---|
| hot store size, fitted to free VRAM with `-ehs -1` | `-ehs N`, `--ecf`, `-fitt MiB` | |
| how fast the heat forgets, and how often the slots re-sync | `--expert-heat-decay`, `--expert-sync N`, `--expert-hyst`, `--expert-dwell`, `--expert-heat-defer`, `--expert-heat-log-period` | Inkling: decay 0.98. Swaps run on a background thread |
| slots pooled across layers by visits per token (looped models get more for their repeated layers) | `--expert-pool auto\|layer\|shared` | `PLAN-inkling2-mini.md` 13, `PLAN-expert-shared-pool.md` |
| tier path: batches up to N tokens use the hot slots; larger ones upload whole expert tensors (op offload) | `--expert-tier-max-tokens N`, `--op-offload-min-batch N` (128 with the hot store) | `PLAN-ngram-mod-expert-cache.md`, `PLAN-qwen36-35b-moe.md` |
| prompt prefill: upload the next split's host experts one split ahead on a second stream; compute buffers sized for a small generation ubatch, grown for large batches | `-epf N`, `-ubg N` | 35B prompts ~1000 tok/s (was ~630 at `-ub 2048`); prefill is PCIe-bound here |
| **fetch lane**: for tier batches of 16+ tokens, the cold experts that cost the CPU more than the PCIe link are uploaded into hot slots (worker thread, own stream) and run on the GPU while the CPU computes the rest; rates fitted online; the hot set is put back when decode starts. Works from mmap | `--expert-fetch off\|auto\|N` (default off) | Qwen prompts of 44-250 tokens 1.3-1.9x. `PLAN-fetch-lane.md`, `PLAN-open-threads-t1.md` |
| fewer host syncs per decode step: split inputs copied async on the device stream, one event per split, overlap of the GPU tail with the CPU split; small reads gathered by one kernel; per-split host work skipped when a graph is only replayed | | `PLAN-host-overhead.md`, `PLAN-open-threads-t2.md` |
| **device launcher**: the GPU launches a head graph itself (device graph launch) behind a wait on a host flag, so no host launch call sits between a CPU split and the next head | default on, env `GGML_SCHED_DEVLAUNCH=0` turns it off | Qwen +6-10% decode; needs `-rdc` for one small file (`ggml-cuda/devlaunch`). `PLAN-open-threads-t2.md` 7 |
| CPU cold-expert op (`GGML_OP_MUL_MAT_ID_COLD`), NVFP4 kernel that decodes a weight row once for two tokens (AVX-512 VBMI + VNNI, AVX2 otherwise), fused CPU SiTU, host pages prefaulted at load | | `PLAN-nvfp4-cpu-kernel.md` |
| **weight streaming** for dense models that do not fit: some layers' weights are uploaded each step behind compute, some run on the CPU, and `auto` moves the split as the context grows | `--stream-weights N\|auto` | Ternary Bonsai 2.5 27B, 1.2-1.7x up to 16K context. `PLAN-ternary-bonsai-27b.md` 19 |

Experiments measured and dropped (reports kept): L3 prefetch of the next layer's experts (`PLAN-l3-prefetch.md`), a host-flag doorbell / pre-queue (`PLAN-host-overhead.md` 7), one graph per token with spin nodes (`PLAN-open-threads-t2.md` 4), an L2 prefetch from SMT siblings and pinning the cold-op threads (`PLAN-open-threads-t3.md`), a shared slot pool against upstream's cache layout (`PLAN-moe-cache-merge.md`). Open work: `PLAN-open-threads.md`, `PLAN-microbatch.md`.

### Context and KV cache

| What | Flags | Notes |
|---|---|---|
| KV cache that grows with the conversation, and shrinks back between requests | `--ctx-max N`, `--ctx-grow-factor`, `--ctx-grow-headroom` | start small with `-c 512`, grow up to `--ctx-max` |
| recurrent and hybrid models: state cells made per sequence on demand, not for every sequence id at load | | needed by hydra heads; `PLAN-parallel-pages.md` |
| a per-request context budget, so an agent keeps room to wrap up | `--ctx-limit N`, request field `n_ctx_limit` | stop type `ctx_limit` |
| KV of the first N layers in host memory | `--kv-cpu-layers N` | `PLAN-kv-host-streaming.md` |
| Qwen4: with that KV in host memory the GPU reads only the rows that sparse attention picked | on by itself; `--kv-cpu-layers 99` keeps all of it there and gives the VRAM to hot experts | simulated 1660 Ti at 77k tokens: 65-68 ms per step, 87-92 with the KV in VRAM, 278 with the whole KV copied. `LLAMA_KV_PINNED=0` does it without pinning the KV: 71-76. `PLAN-qwen4-vram-priority.md` section 8 |
| Qwen4 with experts in host memory: the KV cache is in host memory too, the GPU keeps the rows used last (K/V slots) and gives the rest of the VRAM to hot experts | on by itself; `LLAMA_KV_SLOTS=N` rows per layer (8192), `0` = KV in VRAM as before. Needs 20 KiB of pinned RAM per token | simulated 1660 Ti, ms per step against KV in VRAM: 57 / 56 at 16k, 61 / 66 at 48k, 67 / 89 at 100k tokens. `PLAN-qwen4-kv-hot-slots.md` |
| Qwen4 and Qwen3.5 MoE prompts on cards without tensor cores (`GGML_CUDA_NO_MMA`): attention reads row lists, not the whole cache | on by itself; `LLAMA_KV_ROWS_DISABLE=1` turns it off | simulated 1660 Ti, 12k tokens on top of 77k: 192 -> 568 t/s. `PLAN-qwen4-vram-priority.md` section 9 |
| KV layers spill to host memory when growth does not fit in VRAM, and come back when idle | `--kv-spill-margin` | placement uses real free VRAM (NVML), not the WDDM budget |
| SWA cache sized for the current ubatch and for the sequences that hold state | | `PLAN-inkling2-mini.md` 13, 17 |
| CPU flash attention decode for quantized KV, grouped by query head, AVX-512 VNNI for q8_0 | | |
| RAM slot store: named slot states in RAM, next to the disk ones | `--slot-ram-limit N`, `/slots` with `"store": "ram"` | used by the web UI's hats |
| a slot restore from disk grows the KV cache to the size of the saved state first | `/slots` with `"action": "restore"` | with `--ctx-max` the cache shrinks between requests, and a saved state larger than it failed to load |
| prompt cache matches by text where the tokens differ | | a model can sample an unusual token split of a text (`.` + `\n\n` for `.\n\n`); the next request tokenizes it the usual way and missed the cache from there. Upstream issue [#11970](https://github.com/ggml-org/llama.cpp/issues/11970) |

### When VRAM runs short

On a 6 GB card the hot store fills what is free, so every other allocation can meet a full card. Linux refuses it, Windows refuses or pages. These give VRAM back and go on, where the server failed the request or aborted before. They have no flag of their own; the ones that give back hot slots need the hot store (`-ehs`).

| What | Notes |
|---|---|
| the large ubatch's compute buffers are freed when the ubatch shrinks, so the hot store grows back after a prompt | with `-ubg` |
| the CUDA scratch pool is mapped between steps, with 64 MiB kept free before a prompt batch; hot slots pay for it. Only when the MTP draft has no room for its scratch at all does the target give up its large ubatch | giving it up for spare room halved the target's ubatch for the rest of a long prompt |
| the MTP draft reserves its buffers for image rows too, and a graph that still does not fit frees VRAM and is built again | Qwen3.5, Qwen3.5 MoE and Qwen4. It was "failed to process mtmd chunk" after an image encode. Tested on the laptop, not yet on the home server |
| KV caches that a growth or an image encode moved to host memory come back when a generation starts, the main one first, before the hot store takes the VRAM. While one is out, the compute buffers shrink below `-ubg` to the size of a generation step | with less VRAM simulated on the laptop, Qwen4 35B after an 81k prompt with an image: 7-10 -> 15-19 tokens/s. `LLAMA_UBATCH_STEP=0` turns the small buffers off. `PLAN-qwen4-vram-priority.md` |
| a CUDA graph whose executable does not fit runs node by node, one hot slot is given back and the graphs are tried again; the device launcher turns itself off after an out of memory | |

Env switches that force these paths for a test: `GGML_CUDA_GRAPH_FAKE_OOM=N`, `GGML_CUDA_GRAPH_FAKE_OOM_ONE=N`, `LLAMA_DEBUG_GRAPH_FAKE_OOM=N`, `LLAMA_DEBUG_VRAM_HOG_MIB=N`.

### Speculative decoding

| What | Flags | Notes |
|---|---|---|
| drafter and draft depth chosen per output region (thinking, answer, tool call), from a policy file or tool definitions (`x-llama-draft`) | `--spec-policy FILE\|default` | Qwen4 35B: +11% against a fixed depth. `PLAN-region-drafting.md` |
| draft width that follows the cost of cold experts | `--spec-adaptive-width` | `PLAN-adaptive-draft-width.md` |
| MTP drafts on a trimmed vocabulary (port of upstream [#30380](https://github.com/ggml-org/llama.cpp/pull/30380)) | `--spec-draft-vocab-dynamic N`, `--spec-draft-vocab-rank N` | `PLAN-qwen35-4b.md` |
| MTP draft chain on the device (no host round trip per draft token), and the MTP catch-up merged into the target's batch | `--spec-draft-chain`; env `LLAMA_MTP_NO_MERGE=1` turns the merge off | `PLAN-profile-followups.md` |
| draft context ubatch; DFlash feature source for drafters trained on attention mixes | `--spec-draft-ubatch N`, `--spec-draft-feature-source auto\|mean\|attn_mix` | unsloth and RadixArk DFlash2 drafters need `attn_mix` |
| a cap on DSpark drafter draws, and an adaptive pause | `--spec-draft-adapt F` (off: it loses here) | `PLAN-inkling2-mini.md` 12-13 |
| MMVQ vs MMQ per type and column count on sm_86 (the laptop's 3060 runs MMVQ ALU-bound at 3+ columns under its power cap) | env `GGML_CUDA_MMVQ_MAX_COLS` | `PLAN-qwen35-4b.md` 5 |
| MTP draft state kept in step across image and audio chunks, and across KV growth | | |

### Hydra heads (parallel continuations of one request)

| What | Flags | Notes |
|---|---|---|
| one shared root, N tails decoded together as one batch; heads part at near ties, each head can reflect; the web UI shows them as a group | `--hydra-heads N` (needs a unified KV cache, which it turns on) | `PLAN-hydra.md`, `PLAN-hydra-phase2.md`, `PLAN-parallel-pages.md` |

### Images (mmproj)

Upstream folded `clip.cpp` into `mtmd` in this sync; the fork's features below are rebuilt on upstream's new encoder code.

| What | Flags | Notes |
|---|---|---|
| encoder weights in host memory, compute buffers only while encoding | `--mmproj-weights-host`, `--mmproj-compute-lazy` | `PLAN-mmproj-lazy-vram.md` |
| an image encode borrows the KV cache's VRAM and gives it back; fails the request, not the server, when it does not fit | `--mmproj-vram-reserve`, `--mmproj-cpu-fallback` | `PLAN-adaptive-mmproj.md` |
| a run of images encoded in one go and decoded with the text between them as one batch | `--mtmd-pack` | page images ~2x, thumbnails ~3.9x, Qwen4 1.55x; `PLAN-image-prefill.md` |
| vision heads of 72 padded to 80 so flash attention takes the MMA path | | `PLAN-image-prefill.md` |

### Sampling and loops

| What | Flags | Notes |
|---|---|---|
| repetition penalties and DRY that skip the prompt, and pause inside tool calls | `--rep-skip-prompt`, `--rep-skip-tool-calls` | |
| stop when the output is one sequence repeated | `--repetition-stop N` | stop type `repetition` |
| **loop guard**: watches thinking and answer for a reply that goes in circles (word novelty and exact repeated lines), then closes it, adds a system note and opens a new reply. `reflect` mode lets the model judge the loop first, on a copy of its context parked in RAM. Safe with JSON-schema replies | `--loop-guard off\|log\|note\|reflect`, `--loop-guard-trace DIR`, request fields `loop_guard*` | needs a chat template that renders a late system message: `models/templates/*-loop-guard.jinja`. Clients get `loop_guard` events in the stream. `PLAN-loop-guard.md`, `PLAN-loop-guard-json-schema.md` |
| a thinking switch for templates that ignore `enable_thinking` (Inkling 2) | `enable_thinking: false`, `reasoning_effort: "none"`, `--reasoning off` | `PLAN-inkling2-mini.md` 17 |

### Sharing the GPU with other programs

| What | Flags | Notes |
|---|---|---|
| pause, resume and interject a running reply; lend the server's VRAM to another program for a while (grant, renew, release, expiry) and take it back, the model's fixed weights too if asked (see below) | `POST /v1/chat/completions/control`, `GET`/`POST /gpu/lease`, `POST`/`DELETE /gpu/lease/<id>`, `--gpu-lease-weights` | the CUDA pool can report, reserve and trim its memory. `PLAN-gpu-lease.md` |
| who uses the server now, and who waits; the web UI shows it as a chip and in the reply that waits | `GET /activity`, request header `X-Client-Name` | works while the main loop is held up, never shows prompts. `PLAN-busy-indicator.md` |
| free VRAM read from NVML, and a learned "keep free" amount after the Windows driver first refuses an allocation | | WDDM refuses allocations with ~350 MiB still free |

**Lending the weights too.** A normal lease moves out the large compute buffers, the hot store and the KV cache. The rest of the model's weights stay on the card unless both sides opt in: start the server with `--gpu-lease-weights`, and put `"weights": true` in the request:

```sh
curl http://localhost:8080/gpu/lease -d '{"bytes": 4000000000, "ttl_ms": 60000, "holder": "Painter", "weights": true}'
curl -X DELETE http://localhost:8080/gpu/lease/<id>   # the "lease" value of the answer
```

- The weights go last, only when the rest did not free `bytes`. They wait in host memory, which needs that much free RAM, and come back to the same addresses at the release.
- Qwen4-35B-A3B on the 6 GB laptop: 4.3 GB freed instead of 1.9 GB, up to 1 s to lend and 0.9 s to take back. Not tried on the home server.
- The answer has `"partial": true` when less than `bytes` came free; the holder decides if that is enough.
- `ttl_ms` is 10 s by default and 10 min at most; `POST /gpu/lease/<id>` renews it. No reply is written while the lease lasts.
- **The holder must free its VRAM before the lease ends.** With weights lent, the server waits about two minutes for the memory and then aborts, because it can do nothing without them.

**Writing a program that calls this server?** Send the header `X-Client-Name: <short name>` with every request that uses the model, so the others who share the server see who keeps it busy. Rules and an example are in [AGENTS.md](AGENTS.md#this-fork-programs-that-call-the-server-must-say-their-name), the endpoint in [tools/server/README.md](tools/server/README.md#get-activity-who-uses-the-server-now).

### Models this fork adds or extends

- **Ternary Bonsai 27B / 2.5 27B**: PQ2_0 (fork-only group-128 Q2_0) and faster PTQ1_0 kernels on the CPU (AVX-512, 4 rows x 1-4 columns) and on NVIDIA (planar mat-vec, MMQ loader), `examples/ternary-repack` (lossless PTQ1_0 to Q4_0 or PQ2_0), and `--stream-weights auto`. `PLAN-ternary-bonsai-27b.md`.
- **Qwen4-35B-A3B** (`qwen4exp`): `--ctx-max` for its indexer cache, `--mtmd-pack` with text as token ids, n-gram table files read on demand. **Gemma 4 26B-A4B**: MTP drafter fixes for a shared KV cache that grows. `PLAN-gemma4-26b.md`.
- **Inkling 2 Mini**: upstream's model, with the hot store, the fetch lane and the thinking switch above. `PLAN-inkling2-mini.md` (written for the fork's earlier port).
- **LFM3-VL**: graph-expand and `ssm_conv` (k = 7) fixes; templates `LFM3*.jinja`.
- **Qwen3.5-4B / Qwen3.6-27B / Qwen3.6-35B-A3B**: tuning plans `PLAN-qwen35-4b*.md`, `PLAN-qwen36-27b.md`, `PLAN-qwen36-35b-moe.md`.

### Web UI (`ui/apps/chat`)

- thinking and response prefill, per turn and as a default
- office files (docx, pptx, ...) attached through a server tool, missing-font warning, download of the saved file
- hats: a chat can wear a saved prompt cache (system prompt, tools and documents) restored from the RAM slot store
- hydra: start a hydra request and read its heads as a group
- a tool loop goes on while the page is away (a locked phone, a closed tab): the server does the next steps, the page collects them when it is back. Only tools that run without asking; an approval waits for the user. `PLAN-work-while-locked.md`
- a reply is not lost when a phone locks or the page is reloaded: the server goes on writing it and keeps it for 12 h (in RAM, until a restart), and the page finds it again by request id (`X-Stream-Request-Id`)
- any file type can be attached, up to 72 MB: text under 1 MB goes into the message, the rest is saved by a server tool whose name ends in `_put_file` and the model gets the path. Without such a tool only the usual types work
- a tool call with cut-off arguments goes back to the model with its error, so it can call again
- busy chip: who else uses the server, and what a waiting reply waits for; Settings has a name for this device
- loop guard: holds the split reply and the system note as separate messages, also inside agentic tool loops, and shows the reflection

### Other

- `GGML_CUDA_NO_MMA` builds for Turing cards without the MMA paths (the home server's 1660 Ti)
- large messages to stdio MCP servers go out at full speed on Windows (a 32 MB upload took about 90 s)
- Ctrl+C ends the server cleanly, also with requests open
- Windows shared builds export all llama symbols
- `examples/rs-rollback`: recurrent-state rollback checks for hybrid models

### Building and working on this fork

- Builds here use `build-cuda` (MSVC, CUDA, sm_86 on the laptop, `-DGGML_NATIVE=OFF` with AVX2 / FMA / F16C / AVX-512 / AVX-512 VNNI / VBMI on: MSVC's native detection does not turn VNNI on). The home server builds for sm_75 with `GGML_CUDA_NO_MMA`.
- The web UI is built from source with `-DLLAMA_BUILD_UI=ON -DLLAMA_USE_PREBUILT_UI=OFF` and Node 22.13+ on `PATH`. Upstream's lock file is written by npm 11 (Node 24); with Node 22's npm 10, set `npm_config_legacy_peer_deps=true` or `npm ci` refuses it. Without npm, CMake downloads upstream's prebuilt UI (pinned to the release of the last sync) and the fork's UI changes are missing.
- `ninja-build.bat [target]` is a quicker CUDA build for tests on the laptop: it compiles several CUDA files at once, into `build-ninja`. It has no web UI and no tests.
- Before an upstream sync, and before adding fork code to a file upstream owns, read `FORK-SYNC.md`: where the merge work comes from and how to keep it small.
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

![llama.cpp](https://raw.githubusercontent.com/ggml-org/llama-brand/refs/heads/master/logo/svg/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>LLM inference in C/C++</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Release](https://img.shields.io/github/v/release/ggml-org/llama.cpp?color=brightgreen)](https://github.com/ggml-org/llama.cpp/releases?q=tag:v1)
[![Nightly](https://img.shields.io/github/v/release/ggml-org/llama.cpp?label=nightly&filter=b*&color=orange)](https://github.com/ggml-org/llama.cpp/releases?q=b)
[![Server](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/server.yml?label=Server)](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml)
[![Docker](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/docker.yml?label=Docker)](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml)
[![Winget](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/winget.yml?label=Winget)](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml)

[v1.0.0](https://huggingface.co/blog/ggml-org/llama-cpp-v1) / [ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/pulls?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Asanmai%20OR%20author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Athelittlefireman%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3AmasterFoad%20OR%20author%3Aallozaur%20OR%20author%3AAndreas-Krebbel%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Achaxu01%20OR%20author%3Alhez%20OR%20author%3AAlekseiNikiforovIBM%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming%20OR%20author%3Aynankani%20OR%20author%3Aanujj%20OR%20author%3AAaronStGeorge%20OR%20author%3Aanavp-nvidia%20OR%20author%3AGeramy%20OR%20author%3Atboinovski1%20OR%20author%3Awanghqc)%20sort%3Aupdated-desc) / [dev stats](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## Description

The main goal of `llama.cpp` is to enable LLM (and MLLM) inference with minimal setup and state-of-the-art performance on a wide range of hardware - locally and in the cloud.

The `llama.cpp` project is built on top of the [ggml](https://github.com/ggml-org/ggml) library.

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
            <img width="1392" height="958" alt="Llama Chat, the built-in chat app, against `llama serve` running Qwen 3.6" src="https://github.com/user-attachments/assets/b402f972-2e32-4def-8771-8d849f08cf2e" />
            <i>Llama Chat, the built-in chat app, against <b>llama serve</b></i>
        </td>
    </tr>
<table>

## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [Text-to-speech (TTS) models](docs/multimodal/tts.md)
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
- [google/wuffs](https://github.com/google/wuffs) - Single-file image format decoder, used by multimodal subsystem - Apache 2.0 or MIT license
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++ - Public domain
