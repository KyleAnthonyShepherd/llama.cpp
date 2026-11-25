# PLAN - L3 prefetch of the next visit's cold experts (agent 1 of 3, November 2026)

Written 2026-11-24 from `PLAN-inkling2-mini.md` section 18.1. Two other agents work at the same time (`PLAN-host-overhead.md`, `PLAN-fetch-lane.md`); read "Shared rules" before anything else.

## 0. Shared rules (all three agents)

- **Read `AGENTS.md` first.** Code comments short and plain (ASD-STE100 style), ASCII only, no hard wrapping, no commits or pushes without Kyle's explicit OK for each one; commit messages end with `Assisted-by: Claude` (not `Co-authored-by`).
- **Worktree.** Work in your own worktree, never in `I:\Kyle_Shepherd\opt-llama` (Kyle's main folder, his server runs from its `build-cuda` on port 8080: do not stop it or relink there) and not in `opt-llama-inkling` either. Create it from the `inkling2-mini` commit that holds section 18 (Kyle commits that work first; if `git -C I:\Kyle_Shepherd\opt-llama-inkling status` still shows the section 18 files modified, stop and ask):
  `git -C I:\Kyle_Shepherd\opt-llama-inkling worktree add I:\Kyle_Shepherd\opt-llama-l3pf -b l3-prefetch inkling2-mini`
- **Build.** Configure `build-cuda` in your worktree with the same `-D` options as `I:\Kyle_Shepherd\opt-llama-inkling\build-cuda\CMakeCache.txt` (CUDA on, sm_86, the AVX512/VNNI flags; MSVC native detection does not enable VNNI). Build from PowerShell: `cmake --build build-cuda --config Release --target llama-server llama-perplexity -j 16`. Without portable Node 22 on PATH the web UI silently falls back to upstream's: fine for benchmarks, never hand that binary to Kyle as his server.
- **One GPU, one laptop, three agents.** Every run that loads a model (server, perplexity, bench, nsys) holds the GPU lock: `mkdir I:/Kyle_Shepherd/toolbag/locks/gpu` (create `locks` first if missing); if mkdir fails, someone else holds it: wait and retry every 60 s (use a Monitor until-loop, not sleep). Write `I:/Kyle_Shepherd/toolbag/locks/gpu/owner.txt` with your agent name, worktree and start time; `rm -rf` the directory when done, also after a failure. A lock older than 90 minutes whose owner has no running `llama-*` process (`tasklist`) may be removed; say so in your report. Do not start a timing run while a build is going (`tasklist | grep -i "cl.exe\|nvcc"`): builds steal the CPU and spoil the numbers. Keep each lock hold short (one A/B block), so the others can interleave.
- **Measure like the plan does.** Interleaved ABBA rounds (the laptop slows ~1 t/s per run as it heats), at least 2 rounds, report every run, not only means. Kyle's Inkling flags are in `toolbag/bench/inkling2/run_fetch.sh` (`F=...`); Qwen's in `run_qwen.sh`. Models: `I:/Kyle_Shepherd/models/inkling2-mini/Inkling-2-Mini-UD-Q4_K_XL.gguf`, Qwen `I:/Kyle_Shepherd/huggingface/hub/models--unsloth--Qwen3.6-35B-A3B-MTP-GGUF/snapshots/5bc3e238d916f48a861bac2f8a1990a0e9b7e98d/Qwen3.6-35B-A3B-UD-Q4_K_S.gguf`.
- **Exactness.** This model's PPL swings 0.003-0.025 from ulp changes; compare paths with KLD vs stock (`llama-perplexity ... -ehs 0 -ub 32 --kl-divergence-base` once, then `--kl-divergence` per arm, `toolbag/tests/expert_pool/ppl_text.txt`, `-c 512 --chunks 4`). Your change must not move KLD or same-top beyond run noise; a pure prefetch must give bit-identical logits (`--expert-sync -1` fixes the hot set).
- **Files the other agents own.** Agent 2 (host overhead): `ggml/src/ggml-backend.cpp`, `ggml/src/ggml-cuda/*`, `.scale` placement. Agent 3 (fetch lane): `src/llama-expert-tier.*`, the fetch parts of `src/llama-expert-hotstore.*`, `tools/server/server-context.cpp`. Touch them only where this plan says, keep such edits small and say so in the report, since the branches will be merged.
- **Report** in a new section of this file (results, tables, what was not done) and a short summary to the user. Tools and scripts go to `I:\Kyle_Shepherd\toolbag` (Kyle's rule), not into the repo.

## 1. Goal

While the GPU runs a visit's attention and hot experts, the CPU sits idle (~35 ms per Inkling token, ~61 ms per token in all). Use that time to read the next visit's likely cold experts into the L3 cache (i9-11900H: 24 MB, non-inclusive), so the next CPU split computes them from cache instead of DDR4. Output must not change (a cache warm-up only).

Expected: the CPU half of an Inkling token is ~17-25 ms, RAM bound at ~30 GB/s (the NVFP4 vec_dot runs ~8.6 GB/s per thread from cache, ~69 GB/s for 8 threads). Covering 62% of the cold bytes from L3 could cut it to ~12-15 ms: about +10% decode. Strata measured +6% on a 3090 / Ryzen 5950X with DDR4 (`STRATA_L3_PF`, `docs/DETAILS.md` of niko1221/strata). Qwen should gain too (cold ~5.4 MB per visit, 82% coverage at 6 experts).

## 2. What is known (section 18.1)

- Predictor: the router of visit v+1's layer applied to visit v's router input (the normed input the CPU split already holds). Router replica reproduces 100% of the recorded picks.
- Recall on ~1200 decode tokens, live hot store replayed (`toolbag/bench/inkling2/x_predict.py`):
  - Inkling: top-8 overlap 75.8%, 2.07 cold picks per visit; prefetching the top 2 / 3 / 4 cold candidates (9.6 / 14.5 / 19.3 MB) covers 48 / 62 / 71% of the cold bytes at 54 / 46 / 40% precision.
  - Qwen 35B: 82.6%, 3.55 cold picks per visit; 4 / 6 / 8 candidates (7.2 / 10.7 / 14.3 MB) cover 69 / 82 / 89%.
- Inkling: routers `blk.N.ffn_gate_inp.weight` F32 [2304, 128] plus `blk.N.exp_probs_b.bias`, sigmoid gating (selection = sigmoid(logits) + bias); Qwen softmax gating (rank by logits). The routers live on the GPU: keep a host copy (Inkling 24 x 1.2 MB).
- Loop layers: visits 6-17 repeat three times (`vis` order in the dump). The next visit's layer is not always il + 1: build the visit order from the graph (the order of `build_moe_ffn` calls), as `x_predict.py` does from the dump.
- The probe that recorded the dumps (`LLAMA_EXPERT_X_DUMP`, PROBE comments in `src/llama-graph.cpp` and `src/llama-context.cpp`) can be reused to re-check recall after changes.

## 3. Design (adjust after reading the code)

1. **Hint op at graph build.** In `build_moe_ffn` (tier path, merged or per-matmul), after the cold part of visit v, add a CPU-only `ggml_custom_4d` op (n_tasks 1) whose inputs are the visit's router input and whose userdata names visit v+1: its router (host copy), selection bias, layer index and the host expert weight tensors. Same pattern as the fetch plan op (`tier_plan_op` in `src/llama-expert-tier.cpp`). Expand it into the graph explicitly so it is not pruned, and check with `GGML_SCHED_DEBUG=2 -v` that it lands at the end of the CPU split and adds no split. If the custom op cannot sit there, a CPU-backend hook after the cold down op is the fallback.
2. **Plan in the op.** For decode batches (1-2 tokens; skip larger ones), compute the next router's scores for the last token (2304 x 128 MACs, ~20-40 us), take the top N candidates that are cold in the hot store now (host-side hot map: `llama_expert_hotstore::slot_map` / `slot_of`; expose a read-only query, no new locking in the decode path), and hand (address, bytes) ranges to the prefetcher. Return at once.
3. **Prefetcher.** 1-2 dedicated threads, created once, waiting on a lightweight event. They touch each range with loads or `_mm_prefetch(_MM_HINT_T2)` per 64-byte line (measure both; plain loads into a sink may work better on Tiger Lake), and stop at once when the next CPU split starts (an atomic generation counter the cold op bumps on entry). Never write to the weights. Thread placement: `-t 8` uses the 8 physical cores; try the prefetch threads on SMT siblings first.
4. **Knobs (env first, flag only if it wins):** `LLAMA_EXPERT_L3PF=N` (candidates per visit, 0 off), `LLAMA_EXPERT_L3PF_THREADS`, `LLAMA_EXPERT_L3PF_HINT=load|t2|t0`. Log once at start what is on.
5. **Interaction with the fetch lane** (agent 3): the lane only acts on batches of 2+ tokens, the prefetch on decode; with `-lm none` the weights are pinned host memory, still cacheable, so both work together. If both are on, the prefetch should skip experts the plan op will upload (not needed for decode, but keep the userdata separate).

## 4. Steps

1. Worktree, build, baseline: decode t/s Inkling story06 + code06 (Kyle's flags), Qwen with `run_qwen.sh` flags minus hydra; `GGML_SPLIT_TIMES=1` for the CPU ms per token.
2. Micro-check the premise before wiring the graph: a standalone bench in `toolbag/bench/l3pf/` that reads 14.5 MB of an Inkling expert tensor into L3 from 1-2 threads, then runs the NVFP4 cold matvec over it from 8 threads, vs cold from DRAM. If the cache gain is < 1.3x there, stop and report.
3. Implement 3.1-3.3, prefetch off by default. Check bit-identical PPL (`--expert-sync -1`) with it on and off.
4. Sweep N (Inkling 2/3/4, Qwen 4/6/8), threads 1/2, hint type. Decode t/s ABBA, plus `GGML_SPLIT_TIMES` CPU ms and an hit-rate style counter of your own (prefetched bytes that the next cold op used; log once per 500 tokens).
5. Check it does not hurt: prompts (`req_long.json`, `-b 2048 -ub 2048`), the 104-token prompt (`req_p90.json`), DSpark n_max 1 on code, hydra 4 heads (`toolbag/tests/hydra`).
6. Report in section 5 of this file; propose Kyle's command line if it wins.

## 5. Done means

Decode t/s for Inkling and Qwen with the best setting vs off (ABBA, 2+ rounds), CPU ms per token before/after, bit-identical logits, no prompt regression, and a recommendation (keep, default on, or drop with the reason).

## 6. Results (2026-11-24, worktree `opt-llama-l3pf`, branch `l3-prefetch`, uncommitted)

**Recommendation: drop.** On this laptop (i9-11900H, Tiger Lake-H, DDR4) the prefetched lines mostly do not stay in L3, so the cold op gains little even when the prediction is right, and the extra ops cost more than that. Inkling decode -14 to -23%, Qwen -9%. Output unchanged.

### 6.1 Premise (step 2): fails the 1.3x bar

`toolbag/bench/l3pf/l3pf_bench.cpp` (outputs `out_nvfp4*.txt` there): NVFP4 matvec 2304 cols, 8 compute threads, after a 256 MiB flush, median of 30-40.

| weights | hot repeat | cold (DRAM) | after prefetch, best of load/t0/t2 x 1-16 threads | prefetch time |
|---|---|---|---|---|
| 4.3 MiB (1 expert) | 0.073-0.075 ms | 0.174-0.187 | 0.138-0.151 (1.15-1.26x) | 0.15-0.6 ms |
| 8.5 MiB (2) | 0.169 | 0.333 | 0.244-0.278 (1.2-1.36x) | 0.29-0.68 ms |
| 12.8 MiB (3) | 0.204-0.222 | 0.431-0.483 | 0.336-0.39 (1.1-1.3x) | 0.47-1.3 ms |

- More prefetch threads do not help (x8, x16 same as x4). `nta` is worst. The "hot repeat" 2.2x comes from the 8 compute cores' own L2s, not from L3.
- Direct check, one reader thread, 12.8 MiB: DRAM 21.0 GB/s, re-read right after reading it itself 22.6 GB/s, after another core read it 22.4 GB/s. At 4.3 MiB: 21.5 / 30.1 / 28.1. So a streamed read of more than a few MiB is mostly not kept in this non-inclusive L3 (clean L2 victims are dropped).
- Reading 12.8 MiB takes 0.5-0.9 ms from 1-4 threads: about the whole GPU window of one Inkling visit (~0.7 ms).

The bar was missed, but the integration was already built, so it was measured end to end to confirm.

### 6.2 What was built (env only, off by default)

- `src/llama-expert-l3pf.{h,cpp}` (new): prefetch threads (detached, condvar wake), host F32 copies of the routers, a host mirror of the hot store cold masks, the visit order learned per (model, layer) from earlier graph builds, two CPU `ggml_custom` ops (n_tasks 1). Stop op = first CPU node of a visit (stops the threads, counts hits); hint op = last CPU node (copies the last token's router input, wakes the leader thread). The leader scores the next visit's router (sigmoid + selection bias for Inkling, softmax/logits otherwise), takes the N best cold experts, and the threads read them in 64 KiB chunks until the next stop.
- Knobs: `LLAMA_EXPERT_L3PF=N`, `_THREADS` (2), `_HINT` load|t0|t2|nta, `_MAX_TOKENS` (2), `_DRY` (1 = plan but read nothing, 2 = ops only). Stats line `l3 prefetch:` every 20000 visits.
- Small edits in shared files: `llama-graph.cpp` (reset hook; in `build_moe_ffn` tier path: expand the hot part first, then the stop op, then the hint op after the cold part; nothing is built when the env is unset), `llama-expert-hotstore.cpp` (mirror call in `update_luts`, retain/release in ctor/dtor), `src/CMakeLists.txt`.

### 6.3 Inkling decode, Kyle's flags (`run_fetch.sh` F), ABBA, gen t/s (`toolbag/bench/l3pf/out_ink_ab*.txt`)

| arm | story06 | code06 |
|---|---|---|
| off | 20.59, 18.73 / 20.75, 18.81 / 20.58, 18.80 | 20.66, 18.47 |
| N=3, 2 threads, load | 15.87, 16.56 | 15.83, 16.27 |
| N=3, 1 thread | 17.05, 17.17 | |
| N=3, hint t2 | 17.04, 16.98 | |
| dry (plan, no reads) | 17.65, 17.52 / 17.48, 17.48 | |
| ops only (no thread work) | 17.87, 17.90 | |

Prefetch stats (N=3, 2 threads): cold 1.9-2.15 picks = 9.4-10.7 MiB per visit (replay said 2.07); wake 20 us; plan 210-237 us (the 1.2 MiB F32 router comes from DRAM); only 54-57% of the planned 13.4 MiB is read before the next visit stops it (t2: 67-72%, 1 thread: 30-33%); precision 45-49% (replay 46%); useful = 34-36% of the cold bytes (replay said 62% if all read).

Where the loss comes from:
- **The two ops alone cost ~9%** (~50 us per op). `GGML_SCHED_DEBUG=2`: the decode graph goes from 98 to 122 splits. In about half the visits the stop op becomes its own CPU split in front of the cold split (with only `ffn_moe_topk` as input); the other half keep one CPU split. Not root-caused. The fetch lane's plan op sits in the same place (after hot, before cold), so it may pay the same on 2+ token batches.
- Planning (router read + scoring on the leader thread during the GPU phase) costs ~2% more (dry vs ops).
- The reads add nothing back: real prefetch is equal to or below dry. That matches 6.1.

Even with free ops the ceiling is small: ~35-60% coverage x ~1.2x on the covered part of the ~17-25 ms CPU time per token is ~2-3% decode.

### 6.4 Qwen 35B, `run_qwen.sh` flags minus hydra, MTP n_max 1 (decode batches of 2), ABBA (`out_qwen_ab1.txt`)

| arm | story06 | code06 |
|---|---|---|
| off | 45.81, 41.96 | 46.62, 40.84 |
| N=6 | 42.66, 37.89 | 39.04, 39.38 |

Qwen's GPU window per visit is shorter: 11-22% of the plans start too late, only 19-27% of the planned 7.7-8.9 MiB is read, coverage 11-17% of cold bytes (precision 73-79%), plan 274-321 us (2 MiB router, 256 experts).

### 6.5 Exactness

`llama-perplexity -c 512 --chunks 2 -b 512 -ub 2 -ehs -1 -fitt 256 --expert-sync -1` (2-token batches, so the ops run), KLD against an off base run: off again, N=3 and ops-only all give the same mean KLD 0.000000, max 0.000047, same top 100%. The prefetch does not change the output (the max is the base run's own noise).

### 6.6 Not done

- Prompt / DSpark / hydra checks (step 5): skipped, the feature loses on decode and builds nothing when `LLAMA_EXPERT_L3PF` is unset.
- SMT-sibling pinning, an F16 router copy (half the plan time), making the stop op share the cold split. None of these can change 6.1: the cache does not keep the lines.
- `GGML_SPLIT_TIMES` CPU ms per token: not taken, the end-to-end A/B and the stats were enough to decide.

What could still work on this CPU: prefetch into the compute cores' own L2 (the hot repeat is 2.2x), that is from the ggml CPU threads that run the cold op, slice by slice in the same order. That needs a change in ggml-cpu (spinning OpenMP threads read their next rows), not a side thread. A desktop CPU with an inclusive or larger victim L3 (Strata's 5950X) behaves differently.
