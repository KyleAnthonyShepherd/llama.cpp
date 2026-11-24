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
