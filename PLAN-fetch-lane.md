# PLAN - Fetch lane: the 128-token tier bug, pinned weights, larger batches (agent 3 of 3, November 2026)

Written 2026-11-24 from `PLAN-inkling2-mini.md` sections 18.3 and 18.4. Two other agents work at the same time (`PLAN-l3-prefetch.md`, `PLAN-host-overhead.md`); read "Shared rules" before anything else.

## 0. Shared rules (all three agents)

- **Read `AGENTS.md` first.** Code comments short and plain (ASD-STE100 style), ASCII only, no hard wrapping, no commits or pushes without Kyle's explicit OK for each one; commit messages end with `Assisted-by: Claude` (not `Co-authored-by`).
- **Worktree.** Work in your own worktree, never in `I:\Kyle_Shepherd\opt-llama` (Kyle's main folder, his server runs from its `build-cuda` on port 8080: do not stop it or relink there) and not in `opt-llama-inkling` either. Create it from the `inkling2-mini` commit that holds section 18 (Kyle commits that work first; if `git -C I:\Kyle_Shepherd\opt-llama-inkling status` still shows the section 18 files modified, stop and ask):
  `git -C I:\Kyle_Shepherd\opt-llama-inkling worktree add I:\Kyle_Shepherd\opt-llama-fetch -b fetch-lane inkling2-mini`
- **Build.** Configure `build-cuda` in your worktree with the same `-D` options as `I:\Kyle_Shepherd\opt-llama-inkling\build-cuda\CMakeCache.txt` (CUDA on, sm_86, the AVX512/VNNI flags). Build from PowerShell: `cmake --build build-cuda --config Release --target llama-server llama-perplexity test-backend-ops -j 16`. Without portable Node 22 on PATH the web UI silently falls back to upstream's: fine for benchmarks, never hand that binary to Kyle as his server.
- **One GPU, one laptop, three agents.** Every run that loads a model (server, perplexity, bench, nsys) holds the GPU lock: `mkdir I:/Kyle_Shepherd/toolbag/locks/gpu` (create `locks` first if missing); if mkdir fails, someone else holds it: wait and retry every 60 s (Monitor until-loop, not sleep). Write `I:/Kyle_Shepherd/toolbag/locks/gpu/owner.txt` with your agent name, worktree and start time; `rm -rf` the directory when done, also after a failure. A lock older than 90 minutes whose owner has no running `llama-*` process (`tasklist`) may be removed; say so in your report. Do not start a timing run while a build is going (`tasklist | grep -i "cl.exe\|nvcc"`). Keep each lock hold short. The bisect runs below are many short perplexity runs: take the lock per batch of ~4 runs, not for the whole hunt.
- **Measure like the plan does.** Interleaved ABBA rounds, at least 2 rounds, every run reported. Kyle's Inkling flags: `toolbag/bench/inkling2/run_fetch.sh` (`F=...`); Qwen's: `run_qwen.sh`. Models: `I:/Kyle_Shepherd/models/inkling2-mini/Inkling-2-Mini-UD-Q4_K_XL.gguf`, Qwen `I:/Kyle_Shepherd/huggingface/hub/models--unsloth--Qwen3.6-35B-A3B-MTP-GGUF/snapshots/5bc3e238d916f48a861bac2f8a1990a0e9b7e98d/Qwen3.6-35B-A3B-UD-Q4_K_S.gguf`.
- **Exactness.** PPL swings 0.003-0.025 from ulp changes; correctness checks here use repeat runs (a correct path gives the same chunk values twice with `--expert-sync -1`) and KLD vs stock (`-ehs 0 -ub 32 --kl-divergence-base`, then `--kl-divergence`).
- **Files the other agents own.** Agent 1 (L3 prefetch): a new prefetch op in `build_moe_ffn` and its own files. Agent 2 (host overhead) owns `ggml/src/ggml-backend.cpp` and `ggml/src/ggml-cuda/*` for its work (copies, syncs, graph launches, `.scale` placement). If the 128 bug's fix lands in the scheduler, keep it a small separate commit and describe it in your report so agent 2 can merge it. You own `src/llama-expert-tier.*`, the fetch parts of `src/llama-expert-hotstore.*` and `tools/server/server-context.cpp`.
- **Report** in a new section of this file and a short summary to the user. Tools go to `I:\Kyle_Shepherd\toolbag`.

## 1. Where the lane stands (section 18.3)

`LLAMA_EXPERT_FETCH=N` (env). For a tier batch of >= 2 tokens, a CPU plan op (`tier_plan_op`, `ggml_custom`, first node of the CPU split) counts each cold expert's rows. It moves the most-picked ones to the GPU while the PCIe time stays under the CPU's remaining time: CPU cost per expert = bytes / 30 GB/s + rows x bytes x 7.8 us/MB, link 9.5 GB/s (`LLAMA_EXPERT_FETCH_*` env knobs). Their uploads are queued into N staging slots per (type, shape, role) on the compute stream. The cold part skips the fetched experts, a third GPU part computes them, and the three parts are summed. Staging comes out of the hot store budget. Code: `src/llama-expert-tier.cpp` (`tier_plan_op`, `llama_expert_tier_build_plan`, `build_part` with `LLAMA_EXPERT_TIER_FETCH`), `src/llama-expert-hotstore.cpp` (`allocate`, staging tensors), `src/llama-graph.cpp` (`build_moe_ffn`, the `plan` lines).

Results, all with `-lm none` (pinned weights):
- Exact: KLD 0.0035 vs 0.0033 without; Qwen PPL in band, repeat runs identical.
- Perplexity pass time: Inkling 32-token batches 14.2 -> 8.0 s, 64 tokens 13.3 -> 5.7 s (full upload 22.6); Qwen 32 tokens 4.59 -> 3.25, 96 tokens 4.08 -> 2.42.
- Server (Kyle's flags + `-lm none`): 104-token prompt 3.5 -> 2.3 s, 50-token prompt 37 -> 45 t/s, decode unchanged.
- From mmap (pageable) weights: the plan op takes ~8 ms per visit (each `cudaMemcpyAsync` blocks the CPU split thread for the whole upload), so uploads and CPU work run in series; still 1.41x at 32 tokens.

## 2. Task A: the >= 128-token tier bug (first, it blocks task C)

Facts (section 18.4, `llama-perplexity -c 512 -b 512 --chunks 2 -fitt 256 -t 8 -ehs -1 --expert-sync -1 -epf 0 --expert-tier-max-tokens 512`, fetch off):
- Tier batches of >= 128 tokens give wrong PPL that changes run to run. Inkling at 128: 4.08, 14.45, 5.38, 7.5, 10.5, 3.46; at 256: 489; at 512: 1.26M. 96, 120 and 127 tokens: deterministic and right (Inkling 120: 3.2565 twice, 127: 3.2533 twice). Full upload at 128: 3.2650.
- Qwen at 128: chunk 1 always 4.1264; chunk 2 5.5 or 8.4. Correct and repeatable with `--no-op-offload` (5.4021 twice) and with `LLAMA_EXPERT_TIER_PER_MATMUL=1` (5.4384 twice). So for Qwen: merged path (section 9) + op offload (its threshold is 128: `op_offload_min_batch`, set to 128 when the hot store is on, `common/arg.cpp` ~996; `ggml_backend_cuda_device_offload_op` is `batch >= threshold`; the sched rule at `ggml-backend.cpp` ~1412).
- Inkling at 128: still wrong with `--no-op-offload` (3.04 vs 3.25 in two runs) and with per-matmul (9.37 vs 3.25 in two runs). So Inkling has a second trigger at >= 128.
- Ruled out (still wrong with): `-t 1`, `GGML_CPU_DISABLE_FUSION=1`, `GGML_CPU_NO_NVFP4_X2=1`, `GGML_CUDA_DISABLE_FUSION=1`, `GGML_CUDA_DISABLE_GRAPHS=1`, `GGML_SCHED_NO_OVERLAP=1`, `LLAMA_EXPERT_SWAP=sync`, `-epf 0`, `-ubg 128` (no ubatch switching), `-ehs 1` and `-ehs 24` (`--expert-pool layer`).
- With the fetch lane on, 128 / 256 / 512-token batches gave right-looking PPL every time (6 of 6), but that may be luck: not trusted until the cause is known.
- `GGML_SCHED_DEBUG=1 -v` at 128 tokens shows two graph shapes for the same model: ~82 splits (tier serves) and ~122 splits (every `blk.N.ffn_*_exps.weight` uploaded as a 144 MB split input = op offload of the whole expert tensor, with `sched_copy_experts` in `src/llama-context.cpp` ~4514 copying only the used experts). At 96 tokens only the tier shape appears. Find out which shape each executed ubatch uses, and whether a graph built in one shape is reused (graph reuse / `can_reuse`) for a ubatch that expects the other. Mixing the tier's hot store state with `copy_experts`' partial device copies is a strong suspect.
- Mitigation already in: the server widens the tier only to `op_offload_min_batch - 1` (127) (`tools/server/server-context.cpp`).

Approach: reproduce with the shortest run (Qwen, `--chunks 2`, chunk 2 differs), then:
1. Log per executed graph: n_tokens, tier served or not per layer (`tier_lookup`), split count, and which MUL_MAT_ID nodes run where. Check graph reuse across the two shapes.
2. Compare the executed node->backend assignment at 127 and 128 (`GGML_SCHED_DEBUG=2` on the compute graphs, not only the reserve graphs).
3. For Inkling's second trigger: check `copy_experts` (disabled for `LLM_ARCH_INKLING2_LOOP`, `llama-context.cpp` ~4508), the `-epf` pf_input rule (`ggml_backend_sched_pf_input`: whole-tensor upload when picks >= 2 x experts), the SWA cell sizing for 128-token ubatches, and NVFP4 MMQ id handling at ne12 >= 128 (`mmq.cu` dedup_bcast path, `mmid.cu`).
4. Fix at the root; a check that the tier and op offload never take the same batch is acceptable only with a clear reason. Verify: 128 / 160 / 256 / 512 tokens, Qwen and Inkling, two runs each identical, KLD vs stock in band, and server prompts of exactly 128 tokens.

## 3. Task B: pinned weights (`-lm none`) - consequences, and removing the need

Measure what `-lm none` costs and changes, with Kyle's Inkling and Qwen flags:
- Load time, process private/commit memory (`Get-Process` WS / PM, Windows commit charge), and whether a second model or Kyle's 8080 server can still run beside it (64 GB RAM; Inkling 17.6 GB file, Qwen ~19.4 GB pinned).
- The prefault at load (`llama_expert_hotstore::prefault_host`, section 11) and the hot store plant (pinned should be faster), `-epf` prompt speed (section 35b notes: "-lm none required for async prefetch"), long-prompt t/s (`req_long.json`), decode t/s, first-request latency.
- Failure modes: pinning 17-20 GB on Windows (WDDM limits, `cudaHostAlloc` failure fallback, what the log says), the server's `--slot-ram-limit` and checkpoints competing for RAM.

Then try to make the lane work from mmap, best first:
1. **Upload worker thread.** Issue the fetch uploads from a dedicated thread instead of the CPU split's thread 0, so a blocking pageable `cudaMemcpyAsync` no longer stalls the cold experts. Needs a stream the worker owns (the `-epf` copy backend `pf_backend`, or a new one) plus an event the GPU fetch part waits on. The plan op must hand the job over and return at once, and the fetch part must wait on the event before it reads the staging slots. A pageable copy also uses one CPU core and DRAM bandwidth for its staging memcpy, so measure the net effect.
2. **`cudaHostRegister` on the mmapped weights** (`cudaHostRegisterReadOnly`), so pageable becomes pinned without a second copy. Check whether Windows allows it on a file-backed read-only mapping, how long registration takes, and whether it pins the pages in RAM (the same commit cost as `-lm none`?).
3. **Pinned bounce ring** (Strata's fallback, `ink_hybrid.cuh` "pageable + pinned bounce ring"): a worker memcpys expert bytes from mmap into a small pinned ring and uploads from there. This is the same idea as 1 with explicit staging.

Keep the best option that brings the mmap lane within ~10% of the pinned one. If none does, document why and keep `-lm none` as a requirement in the flag's help text.

## 4. Task C: the lane after the fix

1. Let the tier (with the lane) take 128-512-token chunks and compare against the full upload: perplexity pass time at 128 / 256 / 512, and server prompts of 150 / 300 / 500 tokens. Before the bug was understood, the lane looked 1.45-4x faster up to 256 and even at 512. Pick the new tier limit from the crossover, per model if needed (server widen logic), and tune `N` (staging slots) for large batches: N=48 beat N=16 at 128+ tokens in the untrusted sweep. Also consider staging slots that come from the large-ubatch compute reserve instead of the hot store.
2. Check the cost model on real batch shapes: log planned vs actual (upload ms on the stream, CPU split ms) for a few batches and re-fit the three constants (`LLAMA_EXPERT_FETCH_PCIE_GBS`, `_CPU_GBS`, `_ROW_US_MB`). Qwen's experts are 1.77 MB, Inkling's 4.48 / 8.46 MB.
3. Measure DSpark verify (n_max 1, Inkling code06) and hydra 4 heads (`toolbag/tests/hydra`) with the lane on and off: they are 2-8-token batches.
4. Promote `LLAMA_EXPERT_FETCH` to a CLI flag (`--expert-fetch N`, `common/arg.cpp`, `llama_context_params`) if Kyle wants it, with the pinned requirement or the mmap fix from task B.

## 5. Done means

Root cause of the 128 bug with a fix and repeat-run proof on both models; a pinned-weights cost table and a working mmap path (or the reason it cannot work); the lane's tier limit chosen from measurements up to 512 tokens; DSpark / hydra numbers; Kyle's command line for Inkling and Qwen.

## 6. Report (2026-11-24, fetch-lane agent, worktree `opt-llama-fetch`, branch `fetch-lane`, uncommitted)

Tools: `toolbag/tests/fetch_lane/` (`gpu_lock.sh`, `ppl128.sh`, `verify_a.sh`, `sched_diff.py`, `mem_cost.sh`, `small_batch.sh`, `lane_big.sh`, `fit_cost.py`; logs in `out/`). Perplexity runs: `ppl_text.txt`, `-c 512 -b 512 -fitt 256 -t 8 -ehs -1 --expert-sync -1 -epf 0 --expert-tier-max-tokens 512`; "pass" = seconds per 512-token chunk after the first.

### 6.1 Task A: the >= 128-token bug is a missing sync on the output copies (not the tier, not op offload)

- Root cause: commit `13fbe8e338` ("fewer host syncs per decode", on master and every branch) made `llama_context::synchronize()` skip the backend sync when `sync_pending` is false. `graph_compute()` sets it; the expert heat update calls `synchronize()` inside `process_ubatch()` and clears it; `decode()` / `encode()` then queue the logits / embeddings / sampled-token `get_async` copies and never set it again. `llama_get_logits()` then reads the host buffer before the copy lands.
- Why 128: only the last ubatch's copy is unsynced (the next ubatch's sync covers the earlier ones). With `-b 512`, ub 127 leaves a 4-row last ubatch (4 MB of logits), ub 128 a 128-row one (128 x 248k vocab = 127 MB, ~12 ms of D2H), which perplexity reads before it is done. The op offload / overlap / MMQ / fusion clues were all timing.
- How it was found: the executed graphs at 128 are all the tier shape (the 122-split shape is a reserve graph only). Placement at 127 vs 128 differs only in Qwen's layer 6 (its router and shared expert are host NVFP4 weights; op offload takes them at 128) and looked correct. `CUDA_LAUNCH_BLOCKING=1`, `GGML_SPLIT_TIMES=1` (a sync after each split), `GGML_SCHED_NO_OVERLAP=1` and `GGML_CUDA_DISABLE_GRAPHS=1` all still failed. An eval callback that hashed every node of every ubatch gave identical hashes in good and bad runs, `result_output` included: the graph was right, the read-out wrong.
- Fix (`src/llama-context.cpp`): `sync_pending = true;` after the output copies of each ubatch in `decode()`, and after them in `encode()`. Not a scheduler change; agent 2 copied it into `opt-llama-hostov`.
- Proof (2 runs each, chunk values identical): Qwen ub 128 x5 at 4 chunks (before: most 4-chunk runs had a bad chunk, PPL up to 13-42), 160, 256, 512; Inkling 127, 128, 256, 512 (before: 4-14 at 128, 489 at 256, 1.26M at 512; now 3.2554 / 3.2625 / 3.2460). KLD vs stock (`-ehs 0 -ub 32` base, Qwen, 3 chunks): tier ub 128 0.0153, stock ub 128 0.0155, tier ub 512 0.0200 +- 0.005; lane N=48 ub 256 0.0153 (repeat identical), ub 512 0.0175.
- Master has the same bug: any caller that reads many output rows after a decode (perplexity, embeddings, MTP / hydra row copies) can read stale data. Worth cherry-picking the two lines to master.
- `tests/test-backend-ops.cpp`: 60 new MUL_MAT_ID cases with skipped ids at tier shapes (26 slots, 8 used, 96-512 tokens; NVFP4, Q4_K, Q5_K, Q6_K, IQ4_XS). All pass on CUDA; they ruled out the MMQ `-1` path.

### 6.2 Task B: pinned vs mmap; the upload worker makes mmap as good as pinned

Upload worker (`llama-expert-tier.cpp`): the plan op hands the copies to a thread with its own CUDA backend (own stream) and returns. A small CPU op after the cold part (`ffn_moe_fetch_ids`, which also carries the staging ids to the fetch part) waits for the worker and makes the compute stream wait on its event. Slot reuse: the plan op records `ev_free` on the compute stream (past the previous visit's fetch part) and the worker waits on it first. On by default whenever the lane is on (`LLAMA_EXPERT_FETCH_WORKER=0` = old path): it helps pinned weights too, since queuing ~50 copies cost the plan op ~0.3 ms per visit.

Qwen, 64-token batches, lane N=16, pass time (2 rounds): mmap no fetch 4.33 / 4.37 s; mmap + old lane 3.50 / 3.55 (plan op 3.2 ms per visit); **mmap + worker 2.97 / 3.02** (plan op 31 us); pinned + old lane 2.88 / 2.87; pinned + worker 2.68 / 2.68; pinned no fetch 4.48 / 4.46. Same chunk values in every lane arm. mmap + worker is within ~4% of pinned + old lane and ~11% of pinned + worker.

`cudaHostRegister` of the mmapped expert ranges (probe, removed again): works on Windows (17.1 GiB in 120 ranges, 8-13 ms; lane 2.79-2.85 s), but adds the same commit charge as `-lm none`, so it buys nothing over the worker.

Cost of each mode, Kyle's Inkling flags + `LLAMA_EXPERT_FETCH=16`, one server each (64 GB RAM, 43.8 GB free before):

| Inkling | mmap | `-lm none` | mmap + cudaHostRegister |
|---|---|---|---|
| load (to /health) | 9.9 s | 13.3 s | 10.5 s |
| process private bytes | 6.1 GB | 21.2 GB | 6.0 GB |
| system commit added | +6.0 GB | +21.3 GB | +20.9 GB |
| free RAM after load | 27.3 GB | 27.9 GB | 27.2 GB |
| 152-token prompt | 4.86 s | 4.79 s | 4.29 s |
| decode, story 700 tok | 20.6 t/s | 20.7 t/s | 19.3 t/s |
| 10.6k prompt (`-epf 2`) | 577 t/s | 555 t/s | 558 t/s |

Qwen: `-lm none` 52.1 vs mmap 34.2 GB commit, private 24.7 vs 6.7 GB, load 13.8 vs 11.0 s, 8.8k prompt 929 vs 991 t/s. Pinning costs ~15-18 GB of commit charge per model and 3-4 s of load; two pinned models would bring the 64 GB box near its commit limit. No `cudaHostAlloc` failure seen. Recommendation: stay on mmap; the lane no longer needs `-lm none`.

### 6.3 Task C: the lane at 2-512 tokens

**A second bug, found on the Qwen server**: with the lane on, decode fell to ~5 t/s (from ~47). `allocate()` took the staging slots out of `hot_s` (32 -> 31); the context's grow check saw one slot of headroom and called `resize(32)`, which re-planted the store and landed on 31 again: 317 re-plants in one run. Fix (`llama-expert-hotstore.*`): `slots_that_fit()` subtracts the staging bytes (per-layer store), and `allocate()` takes the slots from `hot_s` only on the first allocation. The pooled store (Inkling) was not affected.

Small batches (speculative verify, hydra): the lane loses.

| decode t/s, 2 rounds | no fetch | lane from 2 tokens | lane from 9 tokens |
|---|---|---|---|
| Qwen, MTP n_max 1, code06 | 46.1 / 44.7 | 38.8 / 36.5 | 48.3 / 46.4 |
| Inkling, DSpark n_max 1, code06 | 21.0 / 21.4 | 17.7 / 17.3 | 22.7 / 22.8 |
| Inkling, hydra 4 heads (total) | 33.2 / 31.8 | 26.4 / 25.4 | - |

Perplexity crossover (lane N=16 vs tier only, pass s): 8 tokens Qwen 8.26 vs 7.02, Inkling 21.1 vs 20.6 (loses); 16 tokens 6.30 vs 6.34, 15.1 vs 17.1; 24 tokens 5.14 vs 5.85, 12.9 vs 15.8. New default `LLAMA_EXPERT_FETCH_MIN_TOKENS` = 16.

Large batches, pass time, round 1 / round 2 (round 2 with the re-fitted constants below):

| Qwen | full upload | tier | lane N=16 | lane N=48 |
|---|---|---|---|---|
| 128 | 5.03 / 5.02 | 4.03 / 4.10 | 2.45 / 2.46 | 2.32 / 2.26 |
| 256 | 3.09 / 3.10 | 4.05 / 4.05 | 2.31 / 2.31 | 1.70 / 1.68 |
| 512 | 1.85 / 1.84 | 4.08 / 4.25 | 2.33 / 2.30 | 1.45 / 1.45 |

| Inkling | full upload | tier | lane N=16 | lane N=48 |
|---|---|---|---|---|
| 128 | 12.60 / 12.58 | 14.60 / 14.68 | 6.40 / 6.43 | 5.40 / 5.48 |
| 256 | 6.66 / 6.66 | 14.06 / 14.20 | 6.27 / 6.27 | 4.02 / 4.12 |
| 512 | 3.62 / 3.59 | 13.75 / 13.77 | 6.81 / 6.82 | 3.24 / 3.33 |

N=48 wins at every size up to 512 and is slot-limited at 256+ (every visit fills all 48). N=48 staging costs 120 MiB on Qwen and 592 MiB on Inkling (out of the hot store).

Server: new `llama_expert_tier_fetch_lane()` (512 by default, `LLAMA_EXPERT_FETCH_TIER`); with the lane on, the server widens the tier to it. A first try made a 436-token Inkling prompt 2x slower (8.0 vs 3.9 s): with `-ubg 32` a batch at or under the tier limit stays on 32-token ubatches. So the "grow the ubatch" test now uses its own limit, `llama_expert_tier_split_max()` (the server sets it to the op-offload threshold - 1): a larger batch still grows the ubatch first, then the tier and lane take it as one ubatch.

| prompt s, 2 rounds | Inkling no fetch | Inkling N=16 | Inkling N=48 | Qwen no fetch | Qwen N=48 |
|---|---|---|---|---|---|
| ~130 tok (Inkling 132, Qwen 125) | 3.28 / 3.43 | 2.90 / 2.91 | 3.15 / 3.11 | 1.09 / 0.93 | 0.67 / 0.67 |
| ~155 tok (152 / 161) | 4.07 / 4.08 | 3.43 / 3.29 | 2.81 / 2.80 | 1.90 / 1.85 | 1.09 / 1.07 |
| ~245 tok (252 / 237) | 3.80 / 3.90 | 4.41 / 5.97 | 3.11 / 3.12 | 1.55 / 1.55 | 0.83 / 0.86 |
| ~415 tok (436 / 395) | 3.84 / 3.89 | 7.35 / 7.34 | 4.34 / 4.20 | 1.73 / 1.76 | 1.10 / 1.10 |
| decode t/s (Inkling story 700, Qwen code 500) | 21.4 / 20.9 | 20.4 / 18.8 | 18.0 / 18.6 | 47.6 / 48.1 | 46.0 / 46.3 |

Qwen gains 1.5-1.8x on 125-400-token prompts for -3% decode. Inkling with N=48 gains 1.2-1.45x up to ~250 tokens, loses at ~440 (the full upload wins there in the server) and loses ~13% decode to the 592 MiB of staging. N=16 is too few slots above 128 tokens.

Cost model (`LLAMA_EXPERT_FETCH_TRACE=<file>`, PROBE; `fit_cost.py`), mmap + worker, N=48: uploads run at 5.9-6.2 GB/s (model: 9.5), so at 32-128 tokens they outlast the cold part and the CPU waits 1.6-2.8 ms per visit; the cold part runs 12-45% slower than modeled (row cost fits 12.7 us/MB on Qwen, 18.7 on Inkling, vs 7.8: the worker's staging copies share DRAM bandwidth). Re-fit for pageable weights: `_PCIE_GBS` 6, `_ROW_US_MB` 14 (pinned keeps 9.5 / 7.8, not re-measured). A/B, 2 rounds, fit vs old: Qwen 64 tok 3.08 / 3.11 vs 3.28 / 3.44, Qwen 256 1.69 / 1.69 vs 1.77 / 1.75, Inkling 64 7.40 / 7.54 vs 7.70 / 7.78, Inkling 256 4.25 / 4.23 vs 4.12 / 4.14 (the one loss).

### 6.4 Kyle's command lines (env vars; no CLI flag yet, task C4 waits for Kyle)

- Qwen 35B: `LLAMA_EXPERT_FETCH=48` + the usual flags (mmap, no `-lm none`). Prompts of 125-512 tokens 1.5-1.8x faster, decode -3%, MTP verify untouched (min 16 tokens).
- Inkling 2 Mini: leave it off for chat (decode -13% at N=48). For prompt-heavy work (tool results of 130-300 tokens): `LLAMA_EXPERT_FETCH=48 LLAMA_EXPERT_FETCH_TIER=320`.

### 6.5 Not done / next

- Staging from the large-ubatch compute reserve instead of the hot store (plan 4.1): it would remove Inkling's decode loss, the main thing in the way of turning the lane on by default.
- Per-model tier limit: Inkling's server crossover is ~350 tokens, Qwen's above 512; `LLAMA_EXPERT_FETCH_TIER` is one global value.
- `--expert-fetch N` flag (task C4), if Kyle wants it.
- Pinned-weight constants not re-fitted; `cudaHostRegister` left out (same commit cost as `-lm none`).
