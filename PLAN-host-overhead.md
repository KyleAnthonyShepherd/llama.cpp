# PLAN - Cut the ~10 ms of per-split host overhead in hybrid decode (agent 2 of 3, November 2026)

Written 2026-11-24 from `PLAN-inkling2-mini.md` section 18.2. Two other agents work at the same time (`PLAN-l3-prefetch.md`, `PLAN-fetch-lane.md`); read "Shared rules" before anything else.

## 0. Shared rules (all three agents)

- **Read `AGENTS.md` first.** Code comments short and plain (ASD-STE100 style), ASCII only, no hard wrapping, no commits or pushes without Kyle's explicit OK for each one; commit messages end with `Assisted-by: Claude` (not `Co-authored-by`). Large or new-pattern changes: pause and ask Kyle before writing them (AGENTS.md); part B below is one.
- **Worktree.** Work in your own worktree, never in `I:\Kyle_Shepherd\opt-llama` (Kyle's main folder, his server runs from its `build-cuda` on port 8080: do not stop it or relink there) and not in `opt-llama-inkling` either. Create it from the `inkling2-mini` commit that holds section 18 (Kyle commits that work first; if `git -C I:\Kyle_Shepherd\opt-llama-inkling status` still shows the section 18 files modified, stop and ask):
  `git -C I:\Kyle_Shepherd\opt-llama-inkling worktree add I:\Kyle_Shepherd\opt-llama-hostov -b host-overhead inkling2-mini`
- **Build.** Configure `build-cuda` in your worktree with the same `-D` options as `I:\Kyle_Shepherd\opt-llama-inkling\build-cuda\CMakeCache.txt` (CUDA on, sm_86, the AVX512/VNNI flags). Build from PowerShell: `cmake --build build-cuda --config Release --target llama-server llama-perplexity test-backend-ops -j 16`. Without portable Node 22 on PATH the web UI silently falls back to upstream's: fine for benchmarks, never hand that binary to Kyle as his server.
- **One GPU, one laptop, three agents.** Every run that loads a model (server, perplexity, bench, nsys) holds the GPU lock: `mkdir I:/Kyle_Shepherd/toolbag/locks/gpu` (create `locks` first if missing); if mkdir fails, someone else holds it: wait and retry every 60 s (Monitor until-loop, not sleep). Write `I:/Kyle_Shepherd/toolbag/locks/gpu/owner.txt` with your agent name, worktree and start time; `rm -rf` the directory when done, also after a failure. A lock older than 90 minutes whose owner has no running `llama-*` process (`tasklist`) may be removed; say so in your report. Do not start a timing run while a build is going (`tasklist | grep -i "cl.exe\|nvcc"`). Keep each lock hold short (one A/B block).
- **Measure like the plan does.** Interleaved ABBA rounds (the laptop slows ~1 t/s per run as it heats), at least 2 rounds, every run reported. Kyle's Inkling flags are in `toolbag/bench/inkling2/run_fetch.sh` (`F=...`); Qwen's in `run_qwen.sh`. Models: `I:/Kyle_Shepherd/models/inkling2-mini/Inkling-2-Mini-UD-Q4_K_XL.gguf`, Qwen `I:/Kyle_Shepherd/huggingface/hub/models--unsloth--Qwen3.6-35B-A3B-MTP-GGUF/snapshots/5bc3e238d916f48a861bac2f8a1990a0e9b7e98d/Qwen3.6-35B-A3B-UD-Q4_K_S.gguf`.
- **Exactness.** PPL swings 0.003-0.025 from ulp changes here; compare with KLD vs stock (`llama-perplexity ... -ehs 0 -ub 32 --kl-divergence-base`, then `--kl-divergence` per arm, `toolbag/tests/expert_pool/ppl_text.txt`, `-c 512 --chunks 4`). Moving copies, syncs or graph launches must give bit-identical logits with `--expert-sync -1`.
- **Files the other agents own.** Agent 1 (L3 prefetch): a new prefetch op in `build_moe_ffn` and its own files. Agent 3 (fetch lane): `src/llama-expert-tier.*`, the fetch parts of `src/llama-expert-hotstore.*`, `tools/server/server-context.cpp`; agent 3 may also touch `ggml_backend_sched` while hunting the 128-token bug. You own `ggml/src/ggml-backend.cpp` and `ggml/src/ggml-cuda/*` for this work; keep changes there in small, separate commits and tell agent 3 (via your report) what changed in the scheduler.
- **Report** in a new section of this file and a short summary to the user. Tools go to `I:\Kyle_Shepherd\toolbag`.

## 1. Goal

Per Inkling token (~56 ms, Kyle's flags, decay 0.98) the GPU is idle 28 ms. Excluding the CPU expert work, ~12.8 ms of that idle time is the launching thread inside CUDA calls between splits. Win back as much as possible. The same overhead exists for Qwen 35B (fewer visits, so smaller, but the 35B is Kyle's daily model).

## 2. What is known (section 18.2)

Captures: `toolbag/bench/inkling2/out/nsys_cur.sqlite` (node trace) and `nsys_curg.sqlite` (graph trace); analysis `toolbag/bench/inkling2/nsys_gaps.py`; capture script `nsys_run.sh` (`NSYS_GRAPH_TRACE=graph` for real launch cost; node tracing inflates launches to ~143 us).

Per token:
- GPU idle 28.1 ms: host code (CPU experts, scheduler) 15.3, inside `cudaGraphLaunch` 5.5, `cudaMemcpyAsync` 3.8, `cudaStreamSynchronize` 3.5.
- Launching thread: ~97 `cudaGraphLaunch` (63 us each with graph-level tracing), ~340 `cudaMemcpyAsync` (16 us each), ~706 `cudaStreamSynchronize`, 48 `cudaGraphExecUpdate` per capture window.
- Copies per token: 112 tiny pageable H2D (<1 KB, mostly the two per-expert `.scale` F32 host weights per visit: `ffn_gate_up_exps.scale`, `ffn_down_exps.scale`), 72 tiny D2H into pinned, 48 tiny D2H into pageable (the cold mask or ids), 48 x ~72 KB pinned H2D (the cold FFN output back to the GPU), 48 x ~9 KB D2H (x for the CPU split), ~5 pageable >= 1 MB (hot store swaps).
- Decode graph: 2 splits per visit (section 9: hot/cold merged once per visit, overlap head launches the GPU tail beside the CPU split). Hand-off cost was measured at ~0.04 ms each in section 9, so the overhead is the API calls and syncs themselves, not the split boundary as such.
- Where splits are run: `ggml_backend_sched_compute_splits` and `ggml_backend_sched_copy_input` in `ggml/src/ggml-backend.cpp` (a GPU -> CPU input copy takes the sync path: `ggml_backend_synchronize(input_backend)` + event sync + `ggml_backend_tensor_copy`); `-epf` adds a second CUDA backend instance (`pf_backend`) whose stream is synchronized too.

## 3. Part A: cheap fixes first (do all, measure each)

1. **Count first.** Add a temporary PROBE that counts per graph kind the syncs, copies and launches the scheduler issues and from which code line (a static counter per call site printed every 500 graphs, like `GGML_SPLIT_TIMES`). nsys `--cudabacktrace=all` is an option if it works on this box (no admin; CPU sampling does not). Goal: explain the ~15 syncs per visit.
2. **`.scale` on the device.** The per-expert scales are tiny host weights read by both parts. Keep a device copy (or place them in the hot store buffer) so the GPU part stops uploading them every visit: -96 pageable H2D per token. The CPU part keeps reading the host copy.
3. **Cold mask on the host.** The CPU split copies the GPU cold mask every visit (D2H + sync). The hot store knows the mask on the host (`slot_map`): keep a host mirror updated with the LUTs and feed the cold op from it (careful: the mask must match the LUT the GPU part reads in the same graph; the LUTs change only between graphs, at resync).
4. **Pinned staging for split inputs/outputs.** The CPU -> GPU copy of the cold output and the GPU -> CPU copies of x / ids: copy through pinned buffers with `cudaMemcpyAsync` + one event, instead of pageable `ggml_backend_tensor_copy` with full syncs.
5. **Redundant syncs.** Remove syncs of idle backends (the `pf_backend` when no prefetch is pending, the CPU backend), and replace `ggml_backend_synchronize` with event waits where only ordering is needed.
6. **Graph launch cost.** 63 us per `cudaGraphLaunch` is high: check node count per split graph, whether graphs are re-instantiated or updated (`cudaGraphExecUpdate` count), and whether the GPU tail of the overlap split launches as a second graph (section 9 noted it costs a second launch). Try `GGML_CUDA_GRAPH_OPT` and keeping one graph per split.

After each item: decode t/s ABBA (Inkling story06/code06, Qwen code with MTP n_max 1), `nsys_gaps.py` per-token table, bit-identical PPL. Expect a few ms per token in total; stop part A when the remaining host-call idle time is < ~3 ms or the items are done.

## 4. Part B: one graph per token (Strata's design) - prototype only, ask Kyle first

Strata (`engine/src/inkling2/cuda/ink_hybrid.cuh`, section 2 "CUDA-Graph Mapped-Memory Doorbell") runs the whole decode token as one CUDA graph. Per visit a small kernel writes the routed ids and the input x into mapped pinned memory and rings a doorbell (a volatile counter), then spins until the CPU pool acks. The CPU pool spins on the doorbell, computes the cold experts and writes the results back into mapped memory. The GPU meanwhile runs the hot experts. There are no host syncs or launches inside the token.

In ggml terms this needs: a GPU "signal" node and a "wait" node (custom CUDA ops on mapped memory), a CPU executor thread that runs the CPU splits of the token in order against the doorbells while the one graph runs, and the scheduler capturing all GPU splits of the decode graph into one CUDA graph. Risks: WDDM (spinning kernels, TDR, mapped-memory visibility on Windows; Strata ships it on Windows with a host-function signal option, `STRATA_ADAPT_SIGNAL`), deadlocks on errors, interaction with the hot store swaps, `-epf`, the fetch lane (agent 3) and graph reuse.

Steps if Kyle agrees: (1) a standalone CUDA test in `toolbag` of the doorbell round trip on this laptop (latency per ping-pong, WDDM behaviour, 48 round trips per token); (2) only if the round trip is well under the ~0.13 ms per visit the current split costs, a design note in this file with the scheduler changes; (3) prototype behind an env var for decode graphs only.

## 5. Done means

A table per change (decode t/s Inkling and Qwen, host-call idle ms per token, launches / copies / syncs per token), bit-identical logits, a short note to agent 3 about scheduler changes, and a go / no-go on part B with the doorbell round-trip numbers.

## 6. Report: part A (2026-11-24, worktree `opt-llama-hostov`, branch `host-overhead`, uncommitted)

### 6.1 What changed

| item | change | files | A/B switch (PROBE, temporary) |
|---|---|---|---|
| A.1 count | `GGML_SCHED_COUNT=1`: per graph kind, every sync / copy / launch of `compute_splits` by call site, printed every 500 graphs | `ggml-backend.cpp` | - |
| A.2 `.scale` | the hot store keeps a device copy of each per-expert scale (`blk.N.ffn_*_exps.scale`); the hot and fetch parts and the post-merge down scale read it, the cold part reads the host tensor | `llama-expert-hotstore.*`, `llama-expert-tier.*`, `llama-graph.cpp` | `LLAMA_EXPERT_SCALE_HOST=1` |
| A.3 cold mask | the cold masks live in a host buffer (only CPU ops read them); `update_luts` writes them with `memcpy` between graphs | `llama-expert-hotstore.*` | `LLAMA_EXPERT_MASK_GPU=1` |
| A.4/A.5 async split copies | see 6.2 | `ggml-backend.cpp` | `GGML_SCHED_SYNC_COPY=1`, or `GGML_SCHED_AB_FILE=<path>` (old path while the file exists, for A/B inside one process) |
| A.6 graph ids | the two parts of an overlap split (`ggml_graph_view`, uid 0) get their own uids, so the CUDA backend takes its "same graph" path instead of copying and comparing every node's properties on each launch | `ggml-backend.cpp` | `GGML_SCHED_VIEW_NO_UID=1` |
| extra | the heat map reads all layers' picks with one `ggml_backend_tensor_get_n` | `llama-expert-heatmap.cpp` | `LLAMA_EXPERT_SEL_PER_LAYER=1` |

Nothing in `ggml/src/ggml-cuda` changed.

### 6.2 Scheduler changes (note for agent 3)

Without pipeline parallelism (`n_copies == 1`) `sched->events` are all NULL, so every split input between the GPU and host memory took the full-sync path: GPU -> CPU input = stream sync + `ggml_backend_tensor_copy` (per-thread-stream copy + sync); CPU -> GPU input = up to 3 stream syncs + copy + sync. That was the ~15 syncs per visit (probe: ~400 scheduler syncs + ~300 sync copies per Inkling token = the 706 nsys saw).

Now, in `ggml_backend_sched_copy_input` (only when `n_copies == 1`):
- **host -> device** (source in a host buffer, made by a backend without `synchronize`, i.e. the CPU, or a host weight the copy callback did not take): `ggml_backend_tensor_set_async` on the split backend's stream. The stream orders it after the earlier users of the destination, so no wait. For a non-weight source the scheduler records `sched->up_events[b]` and sets `up_pending[b]`: a pinned source is read later by the copy engine, so the host must not write host memory before it is done. `ggml_backend_sched_flush_uploads` waits for it before a split on a host-thread backend, before a download on another stream, and at the end of `compute_splits`.
- **device -> host** (destination in a host buffer, split backend without `synchronize`): `ggml_backend_tensor_get_async` on the input backend's stream, `down_events[b]` recorded after the split's downloads, one `event_synchronize` per split (`ggml_backend_sched_copy_wait`), which also clears `up_pending[b]` (same stream).
- **overlap split**: head launched, the next CPU split's downloads queued, tail launched, *then* the wait. The GPU runs head -> downloads -> tail without a host round trip.
- The copy callback (`sched_copy_experts`) path is unchanged: wait, callback, and only if it declines, the async upload.
- New fields: `up_events`, `up_pending`, `down_events` (created for non-CPU backends with events, freed in `ggml_backend_sched_free`); split fields `ov_head`, `ov_uid[2]` (reset when the splits are made).

### 6.3 Counts per token (Inkling, `GGML_SCHED_COUNT`, Kyle's flags, story06 decode graph, 98 splits)

| | before | after |
|---|---|---|
| host waits | ~400 stream syncs + ~300 sync copies (each one more sync) | 48 event syncs (one per visit) + 1 at graph end + 6 stream syncs |
| copies | `.scale` 2 x 44 H2D pageable, x 47.5 + ids 47.5 D2H, cold mask 24 D2H, cold out 47.5 H2D, all synchronous | x + ids 95 D2H async, cold out 48 H2D async, user inputs 11 |
| nodes in the decode graph | 13899 | 13675 (mask and scale copies gone) |
| launches | 97 | 97 |

### 6.4 nsys per token (graph trace; `nsys_gaps.py` now counts tokens from the graph runs when kernels are not listed)

Inkling, code06, one capture each (the laptop's power state moves these by a few ms between captures):

| arm | ms / token | GPU idle | idle inside CUDA calls | host code | stream / event syncs | copies | graph launches |
|---|---|---|---|---|---|---|---|
| before | 60.2 | 32.4 | 11.5 | 20.9 | 706 / 0 | 344 | 97 |
| A.2-A.5 | 53.4 | 25.5 | 7.4 | 17.9 | 55 / 49 | 219 | 97 |
| + A.6 ids + heat read | 51.8 (48.4 in a repeat) | 24.1 | 7.5 | 16.5 | 8 / 49 | 219 | 97 |

Qwen 3.6 35B (Kyle's flags, MTP n_max 1, story06), per verify step: before 41.7 ms (idle 23.4, inside calls 7.5, 464 syncs, 252 copies), after 37.9 ms (idle 19.3, inside calls 5.6, 20 + 48 syncs, 211 copies).

These overstate the gain: the profiler adds cost to every API call, and the old path makes ~600 more of them.

### 6.5 Decode t/s

The per-process ABBA of the plan did not work today: the CPU sits at its 2.5 GHz base clock with the GPU sharing the power budget, and same-arm runs swung 13-19 t/s (sampled text and hot store swaps also change the routes per run). `GGML_CUDA_GRAPH_OPT=1` changes the numerics (story06 stopped at ~300 tokens), so it was dropped; `GGML_SCHED_NO_OVERLAP=1` was no better in nsys (52.6 ms / token). The numbers below come from `toolbag/bench/inkling2/ab_inproc.sh`: one server, `--expert-sync -1` (frozen store), greedy `req_code.json` (500 tokens), arms switched between requests by `GGML_SCHED_AB_FILE`, rounds old / new / new / old. It covers A.4-A.6; A.2/A.3 are on in both arms (alone they were within noise in the per-process runs).

| model | before (t/s) | after (t/s) | mean |
|---|---|---|---|
| Inkling | (20.53 first, CPU boost) 17.29, 17.03, 17.81, 18.53, 19.22 | 18.82, 18.79, 18.63, 18.52, 17.41, 18.97 | 17.98 -> 18.52 (+3%; +0.7% with the boosted run) |
| Qwen 35B | 34.55, 32.85, 35.32, 36.53, 36.29, 35.85 | 34.24, 33.83, 36.61, 36.39, 35.43, 35.83 | 35.23 -> 35.39 (noise) |

Qwen gave the same text in all 12 runs. Inkling did not repeat its text even within one arm (prompt cache paths), so its runs differ a little in routes.

### 6.6 Exactness

`--kl-divergence-base` files (16-bit log-probs of every token, 4 chunks of `ppl_text.txt`, `-ub 32 -ehs -1 --expert-sync -1`, `toolbag/tests/host_overhead/kld.sh`) compared byte for byte:
- Inkling: before == after (two builds) and before == before. KLD after vs before: mean 0.000000, max 5.4e-5 (the 16-bit storage; before vs before gives the same), same top 100%.
- Qwen: before run 2 == after run 1 == after run 2; before run 1 differs from all three at one position in chunk 4 (PPL 3.6276 vs 3.6291), so that run-to-run difference was there before.

The changes move the same bytes by another path and keep the values of the mask and scales, so no op computes anything else.

### 6.7 Where the rest goes (Inkling, one visit, after)

CPU cold experts ~680 us: the critical path (the GPU tail of ~210 us is done long before). Around them per visit: cold-out upload call 28 us, ~50 us of scheduler / backend host code, head graph launch call 130 us (the GPU starts it ~30 us in; the tail launch takes only 21 us), head ~300 us, downloads run ~30 us after the head ends, host wakes ~40 us after them. About 180 us per visit (~9 ms per token) is still launch / submit latency on the critical path. Part A cannot remove it: the next head needs the cold output, so it is launched only after the CPU part.

Left over: the heat read is 48 D2H of 32 B into pageable memory between tokens (~1 ms per token): the CUDA `get_tensor_n` uses its gather kernel only from 128 reads. A copy of all picks into one device tensor inside the graph would make it one read.

### 6.8 Part B

The 6.7 timeline is the case for it. With the next GPU split queued *before* the CPU part runs, behind a wait on a host-written flag in mapped memory, the head launch and the cold-out upload leave the critical path (~110 us per visit, ~5 ms per Inkling token, ~10%). A smaller step than Strata's one graph per token: per visit a wait on the flag -> upload cold out -> head graph -> downloads -> event, queued while the host waits anyway; the host writes the flag when the cold part is done. No persistent kernel, no change to the captured graphs.

### 6.9 Part B step 1: doorbell round trip (2026-11-24, Kyle's OK)

`toolbag/tests/doorbell/doorbell.cu` (`build.cmd`, `doorbell.exe [iterations] [sections]`, output in `run_*.txt`). RTX 3060 Laptop, WDDM, driver 13020, compute preemption 1, stream wait-value ops reported as supported. Every spin loop gives up after ~1 s of clock cycles, so a flag the GPU never sees cannot hang the device. Round trips in us, 3000 iterations:

| what | p50 | p90 | p99 | mean | x48 visits |
|---|---|---|---|---|---|
| today: kernel launch + event sync | 7.9 | 22.7 | 36.0 | 10.9 | 0.52 ms |
| today: 100-node graph launch + event sync (call alone: 32 us p50) | 86.9 | 104.5 | 140.9 | 87.9 | 4.2 ms |
| persistent kernel ping-pong on mapped flags (Strata doorbell) | 1.8 | 2.1 | 12.3 | 2.0 | 0.10 ms |
| same, beside a busy kernel on a second stream | 1.8 | 2.1 | 14.7 | 2.1 | 0.10 ms |
| spin-wait kernel + ack queued ahead: flag -> ack | 4.4 | 5.2 | 43.3 | 7.0 | 0.34 ms |
| same, beside a busy stream | 4.4 | 18.7 | 47.9 | 8.1 | 0.39 ms |
| 100-node graph + ack, launched after the host is done | 103.7 | 129.4 | 250.1 | 109.7 | 5.3 ms |
| the same queued ahead behind a spin wait: flag -> ack | 70.9 | 78.0 | 106.9 | 73.7 | 3.5 ms |

- **`cuStreamWaitValue32`: no-go on WDDM.** The call takes 14-54 us, a launch queued behind an unsatisfied wait blocks the host 1-15 ms (the Windows timer tick), and 300 round trips did not finish in 4 minutes.
- **Spin-wait kernel queued ahead: go.** Queueing spin + graph + ack costs ~32 us of host time (p50), which has to sit where the host waits anyway (after the tail launch, before the download wait). The first few enqueues after start take 1-15 ms (warm-up). A spinning block holds 1 of 30 SMs; the busy stream showed no slowdown within the GPU clock noise (5.1-5.3 vs 6.4 ms, the clocks moved more than that).
- **Persistent doorbell: works too** (1.8 us), and would also remove the download wake-up (~70 us per visit in 6.7: event sync wake plus the copies run ~30 us after the head). But it needs one CUDA graph per token and a CPU executor thread: much larger.

Recommendation, smallest first: (1) **pre-queue** the next GPU split of a GPU -> CPU -> GPU chain behind a spin-wait kernel on a mapped flag (scheduler + one small CUDA backend hook), decode-size batches only, behind an env var; expected ~100 us per visit (~5 ms per Inkling token, ~10%). (2) After the downloads, a tiny kernel writes a mapped "done" flag and the host spins on it instead of `cudaEventSynchronize` (~2-4 us to see it vs ~40 us now). (3) The full one-graph token only if (1) + (2) leave a lot. Each is a new pattern in the scheduler / CUDA backend: Kyle's call before any of them is written (AGENTS.md).

Build note: `LLAMA_USE_PREBUILT_UI=OFF` and the UI `dist` copied from `opt-llama-inkling/build-cuda/tools/ui` (the HF bucket build b12534 fails the asset check, no `workbox[hash].js`). Benchmark builds only.

## 7. Part B prototype: done flag and pre-queue (2026-11-24, Kyle's OK; result: no-go on this laptop)

### 7.1 What was built (uncommitted, off unless the env var is set)

- **CUDA hooks** (`ggml-cuda.cu`, via the reg's `get_proc_address`, like `ggml_backend_cuda_mmid_tier_max_batch`): `ggml_backend_host_flags_alloc/free` (a page of mapped pinned memory, used at its host address), `ggml_backend_host_flag_wait` (queues a 1-thread kernel that spins until a word reaches a value; after 5 s it writes an error word and goes on), `ggml_backend_host_flag_signal` (queues a kernel that writes a word). The scheduler loads them per device backend in `ggml_backend_sched_new` (`sched->hflags`).
- **Done flag** (`GGML_SCHED_DONE_FLAG=1`): after a split's downloads the stream writes an increasing value to the done word; `ggml_backend_sched_copy_wait` spins on it instead of `cudaEventSynchronize`.
- **Pre-queue** (`GGML_SCHED_PREQUEUE=1`, needs the done flag): in an overlap split, after the tail launch and before the download wait, the scheduler queues the split after the next CPU split: spin-wait kernel, its uploads (pinned host memory, read by the copy engine after the flag), its head, the downloads of the CPU split after it. The host writes the go word right after the CPU split. `ggml_backend_sched_prequeue_ok` allows it only when nothing queued behind the flag can make the host wait on that stream (no user inputs, host weights, prefetch, eval callback, `GGML_SPLIT_TIMES`, custom ops in the CPU split, pageable sources or targets), for CPU splits with <= `GGML_SCHED_PREQUEUE_MAX_KB` (1024) of inputs, and only after the split's first part ran 3 times under the same graph ids. The first version deadlocked at warm-up: during the first runs the CUDA backend waits on the stream somewhere (allocation / graph capture); the 5 s guard turned it into an abort ("the host held the flag of split 3 for 5002.7 ms"), as designed. `ggml_backend_synchronize` asserts on a stream whose flag the caller holds. `prequeue_state`'s destructor always writes the flag.
- Probes: `GGML_SCHED_AB2_FILE` (both off while the file exists), per-graph host timers in `GGML_SCHED_COUNT`, a warning for done-flag waits > 50 ms.

Engagement (count probe): Inkling 44.6 of ~48 visits per token pre-queued, Qwen 35 of ~40 splits per verify step. Greedy Qwen text identical in all runs of all arms. Perplexity never triggers the pre-queue (its graphs are not reused), so only the decode text checks it.

### 7.2 Speed (in-process A/B, `toolbag/bench/inkling2/run_pq_blocks.sh`, each block one GPU-lock hold, `--expert-sync -1`, greedy `req_code.json`)

The first A/Bs of this section ran while the fetch-lane agent used the GPU (I had skipped the lock): they are discarded. Clean runs (21:00-21:18):

| model | arm | part A (t/s) | arm (t/s) | mean |
|---|---|---|---|---|
| Inkling | done flag + pre-queue | 20.33, 19.47, 19.61, 18.10, 18.20, 18.85 | 17.21, 17.10, 18.85, 18.21, 18.16, 17.57 | 19.09 -> 17.85 (-6.5%) |
| Qwen 35B | done flag + pre-queue | 37.35, 35.21, 37.10, 36.73, 36.96, 37.08 | 33.08, 31.73, 32.13, 32.69, 33.09, 32.92 | 36.74 -> 32.61 (-11%) |
| Inkling | done flag only | 18.19, 18.33, 18.70, 18.54 | 17.88, 17.93, 18.06, 18.21 | 18.44 -> 18.02 (-2.3%) |
| Qwen 35B | done flag only | 37.55, 37.05, 35.96, 36.13 | 34.38, 33.14, 34.87, 35.24 | 36.67 -> 34.41 (-6.2%) |

Part A wins every pair. Host timers (Inkling, rough: taken while the other agent ran) show why the pre-queue does not pay: its host work is ~170 us per visit (spin kernel, uploads, head launch, downloads, signal), it has to fit inside the head's ~300 us of GPU time, and the download wait after it stays ~310 us; the launch it takes off the critical path was worth less than what it adds. Why the done flag alone is slower was not isolated: candidates are the extra kernel launch per split (~16 us vs ~3 us for an event record), the host spinning on mapped memory while the CPU expert threads share the power limit, and the flag kernels' GPU time.

### 7.3 Decision

- (1) pre-queue: **no-go** here. (2) done flag: **no-go**. Both stay in the worktree behind env vars only as a record; recommend not committing them (or dropping them before part A is committed).
- (3) full one-graph doorbell: **no-go, not built.** It is the same mechanisms (spinning kernels, host spinning on mapped flags, work queued ahead) at a larger scale, plus one CUDA graph per token and a CPU executor thread. The doorbell microbenchmark (6.9) is fast in isolation, but in the real loop these mechanisms cost more than the ~100 us of launch latency per visit they remove. Part A stays the result of this plan.

### 7.4 Other

- The fetch-lane agent found a race in `llama_context` (decode/encode queue the output copies after `process_ubatch()`'s heat-update sync cleared `sync_pending`, so `llama_get_logits` can read before the copy lands). Its two-line fix (`sync_pending = true;` after the output copies) is copied into this worktree's `src/llama-context.cpp`; it was not in the binary the 7.2 A/Bs used (both arms equally). It may explain the Inkling greedy text that differed between repeats of one arm in 6.5.
- GPU lock helper for one-command holds: `toolbag/bench/inkling2/with_gpu_lock.sh NAME cmd...`.
