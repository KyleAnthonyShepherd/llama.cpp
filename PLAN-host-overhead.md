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
