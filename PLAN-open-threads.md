# PLAN - Open threads after the three Strata follow-up agents (November 2026)

Written 2026-11-25 after reviewing the reports of `PLAN-l3-prefetch.md` (worktree `opt-llama-l3pf`, section 6), `PLAN-host-overhead.md` (`opt-llama-hostov`, sections 6-7) and `PLAN-fetch-lane.md` (`opt-llama-fetch`, section 6). All three branches are uncommitted on top of `inkling2-mini` ee4d48615. Phase 0 comes first; threads 1-3 after it can run as separate agents (ownership in section 6).

## 0. Rules (all work under this plan)

- **Read `AGENTS.md` first.** Comments short and plain (ASD-STE100), ASCII only, no hard wrapping. No commit, push or cherry-pick without Kyle's OK for each one; commit messages end with `Assisted-by: Claude Opus 5.5`. New patterns in the scheduler or CUDA backend (thread 2 step 4): stop and ask Kyle first.
- **Never touch** `I:\Kyle_Shepherd\opt-llama` or its `build-cuda` (Kyle's server on port 8080).
- **GPU lock for builds and GPU runs**: `toolbag/bench/inkling2/with_gpu_lock.sh NAME cmd...` (or `mkdir toolbag/locks/gpu` by hand, see the earlier plans). Hold it for builds too: a build spoils every timing run beside it. One A/B block per hold.
- **A/B method.** Per-process ABBA is useless on this laptop (CPU at its 2.5 GHz base, the GPU shares the power limit, same-arm runs swing 13-19 t/s). Use the in-process A/B: one server, arms switched between requests by a flag file (`toolbag/bench/inkling2/ab_inproc.sh`, `GGML_SCHED_AB_FILE` pattern), greedy requests, `--expert-sync -1`, rounds old / new / new / old, at least 6 runs per arm. Prompt-time A/Bs: perplexity pass time with the run-to-run check (two runs give the same chunk values).
- **Exactness**: byte-compare `--kl-divergence-base` files (`toolbag/tests/host_overhead/kld.sh`) for changes that must not move numbers; KLD vs stock (`-ehs 0 -ub 32`) for changes that move work between devices.
- **Reports** go into new sections of this file. Tools into `I:\Kyle_Shepherd\toolbag`.

## 1. Review of the three results

### 1.1 L3 prefetch: dropped, correctly

Tiger Lake-H's L3 is a non-inclusive victim cache that drops clean L2 victims: a streamed read of more than ~4 MiB is not kept (re-read 22.6 vs 21.0 GB/s from DRAM), so a prefetched cold matvec ran only 1.1-1.3x faster. End to end it lost 9-23%. Two separate costs made it worse than "no gain":
- The two CPU `ggml_custom` ops per visit (~50 us each), and the stop op sometimes forms its own CPU split (decode graph 98 -> 122 splits; not root-caused). The fetch lane's plan op and `ffn_moe_fetch_ids` op sit in the same places, so this also matters for thread 1.
- Planning on the CPU: 210-320 us per visit, mostly reading the F32 router from DRAM.

What stays open: the 8-thread "hot repeat" of the bench was 2.2x faster, and that data lives in the compute cores' own L2 (8 x 1.25 MB = 10 MB: ~2 Inkling experts of 4.48 MB, ~5 Qwen experts of 1.77 MB). Kyle's question "L2 only holds 2 experts, and overhead is hard to control" is right for Inkling. Both overheads above are avoidable, though: the prediction can come from the GPU graph and the reads from threads outside ggml. Thread 3 is a gated experiment, not a sure win.

### 1.2 Host overhead: part A is a small real win; part B's no-go is about the partial versions only

Part A found the real cause of the ~706 syncs per token: with one pipeline copy `sched->events` are NULL, so every GPU/host split input took the full-sync path. Async copies on the device stream + one event per split: syncs 706 -> ~57 per token, KLD files byte-identical. Decode: Inkling +3%, Qwen flat (in-process A/B). Worth committing.

Part B built two smaller cousins of Strata's doorbell, and both lost (done flag -2.3 / -6.2%, + pre-queue -6.5 / -11%). The full one-graph design was not built; its no-go is an extrapolation. What the prototypes kept, and Strata's design does not have:
- **Per-visit host API calls stayed.** The pre-queue moved ~170 us of host work per visit (spin kernel launch, uploads, head graph launch at ~130 us, downloads, signal) to another point. Strata has none of it: one graph launch per token, and the activations move through mapped pinned memory that kernels read and write directly (no `cudaMemcpyAsync`, no events). The 6.7 timeline puts ~180 us per visit (~8.6 ms per Inkling token) on the critical path; only removing the calls removes it.
- **The CPU side still woke the ggml threadpool per split.** Strata's CPU pool is a set of persistent workers that spin on the doorbell and compute the cold experts; ours wakes OpenMP threads for every CPU split (MSVC OpenMP, `GGML_OPENMP=ON`) and then waits ~40 us to see the download event.
- **Spinning costs power on this laptop.** The done flag alone lost 2-6% (host spinning on mapped memory while 8 expert threads share the power limit, plus an extra kernel launch per split). Strata spins too, but its numbers are from desktops. Tiger Lake has WAITPKG (`umonitor` / `umwait` / `tpause`): a low-power wait on a cache line that wakes when the GPU's PCIe write invalidates it. Not tried.
- **Device-side launch was not tried.** A small device kernel that waits on the host flag and launches the next head graph from the GPU (CUDA device graph launch, `cudaGraphInstantiateFlagDeviceLaunch`) would take the 130 us host launch off the critical path without a one-graph rewrite. Whether WDDM supports it is unknown.
- Cheaper knobs not tried: `cudaSetDeviceFlags(cudaDeviceScheduleSpin)` (ggml-cuda sets it only for cc 12.1, `ggml-cuda.cu` ~502; sm_86 runs on the runtime's default heuristic) and a `cudaEventQuery` + pause loop instead of `cudaEventSynchronize` for the ~40 us wake.

So there may be ~5-9 ms per Inkling token (~10-17%) left. But the full design is the largest change on any of these lists, and this laptop's power limit is a real risk. Thread 2 gates it behind a synthetic-token benchmark under real CPU load.

### 1.3 Fetch lane: works; needs cleanup, and its staging competes with the hot store

The 128-token "tier bug" was a missing `sync_pending = true` after the output copies in `llama_context::decode()` / `encode()` (from commit 13fbe8e338). It is also on **master**: any caller that reads many output rows can read stale data (perplexity, embeddings, MTP / hydra row copies). This is the most urgent item here.

The upload worker (own stream + events) makes mmap weights as good as pinned (within ~4-11%), so `-lm none` (+15-21 GB commit) is not needed. A resize loop bug (Qwen decode 5 t/s) was fixed. The lane loses below ~16 tokens (MTP verify -17%, hydra -20%): the minimum is now 16.

Results: Qwen N=48 is 1.5-1.8x on 125-512-token prompts for -3% decode. Inkling N=48 is 1.2-1.45x up to ~250 tokens, but staging takes 592 MiB from the hot store (-13% decode), so it is off by default.

Open:
- **Staging competes with the hot store.** The agent's proposal: take staging from the large-ubatch compute reserve. A second option: admit fetched experts straight into hot store slots (Strata's `STRATA_ADAPT_FETCH`), which needs no staging VRAM at all. Section 3.1 compares the two.
- **Configuration is eight env vars** (`LLAMA_EXPERT_FETCH`, `_MIN_TOKENS`, `_TIER`, `_WORKER`, `_PCIE_GBS`, `_CPU_GBS`, `_ROW_US_MB`, `_TRACE`). The cost model's constants are wrong by 30-50% depending on pinned vs mmap. One tier limit (`_TIER`, 512) serves both models, though Inkling's crossover is ~350 tokens.
- **Extra CPU ops**: the plan op and `ffn_moe_fetch_ids` may add splits, as the L3 ops did.

## 2. Phase 0: consolidate (one agent, first; Kyle's OK at each commit)

1. **master fix.** Cherry-pick-ready commit of the `sync_pending` fix alone (two lines in `src/llama-context.cpp`, from `opt-llama-fetch`), on a branch off master, with a perplexity proof on master (Qwen `-ub 128 -b 512 --chunks 4`, two runs identical; before: bad chunks). Kyle decides on the cherry-pick to master and rebuilding his server.
2. **host-overhead**: commit part A only (A.1 count probe as a `WIP:` commit or dropped, A.2-A.6, heat read). Drop the part B code (done flag, pre-queue, CUDA host-flag hooks) from the branch, but keep `toolbag/tests/doorbell` and the report sections.
3. **fetch-lane**: commit as is (sync fix, worker, resize fix, min 16, split limit, tests), PROBE parts as `WIP:`.
4. **l3-prefetch**: commit only `PLAN-l3-prefetch.md` (the report); discard the code. `toolbag/bench/l3pf` stays.
5. Merge `host-overhead` and `fetch-lane` into `inkling2-mini`. They overlap in `llama-expert-tier.cpp` (hostov +22: device `.scale`, host mask; fetch +217), `llama-expert-hotstore.*`, `llama-context.cpp` (both carry the sync fix), `llama-graph.cpp`. Resolve conflicts with care in the tier's `.scale` / cold-mask handling: the fetch part must read the device `.scale` copy, and the plan op must take the host cold mask (hostov A.3) instead of the GPU mask it reads today.
6. Re-check the merged build: KLD byte-compare vs the hostov build with the lane off; lane on: Qwen and Inkling perplexity at 32 / 128 / 512 tokens (two runs identical); the in-process decode A/B lane off vs part-A-only build.
7. Update `PLAN-inkling2-mini.md` with a section 19 summary and the memory notes.

## 3. Thread 1: fetch lane without the hot store tax, and a clean switch

### 3.1 Staging that does not cost decode

Compare two designs on Inkling, where the tax hurts (592 MiB at N=48 is ~13% decode):

- **A. Admit fetched experts into hot slots (preferred, no extra VRAM).** The plan op picks victim slots and the worker uploads the fetched expert into them. The fetch part reads the slot, and the expert is resident from then on (its heat is updated; the next resync confirms or evicts it). Strata measured +5-10% decode from admitting on fetch (`STRATA_ADAPT_FETCH=1|2`, `docs/DETAILS.md`). Safety rules:
  - A victim must be picked by no row of the current visit.
  - It must not be read later in the same graph through a LUT baked at graph build. Easy for the per-layer store with one visit per layer (Qwen). Hard for the pooled store with looped layers (Inkling), whose later visits share slots. There the LUT entries (device `hot_lut`, the host cold mask from hostov A.3) must change in stream order before the next visit reads them. Otherwise restrict victims to the slots of layers this graph will not visit again.
  - Coordinate with the background swap thread (`pending_map`, `swap_pending`).
  - The heat keeps its decay; the prompt's experts may push out decode experts until the next resync: measure decode right after a 300-token prompt.
- **B. Staging from the large-ubatch compute reserve** (the agent's proposal). Allocate staging only while a lane batch runs, from the memory the large ubatch's compute buffers use. Cheaper to write, but the ubatch switch costs a hot store resize (~0.6 s per switch: section 11). Lane batches currently stay on the small ubatch for this reason (`llama_expert_tier_split_max`). So B pays off only together with a cheap resize (VMM-backed hot store, section 11 open item) or with lane batches that already run on the large ubatch.

Steps: prototype A on Qwen first (per-layer store, simple rules), then on Inkling with the stream-ordered LUT update. If A's looped-layer rules get too complex, fall back to B for Inkling. Measure: prompt times at 130 / 250 / 440 tokens, decode right after each prompt and in steady state, hit rate (`LLAMA_EXPERT_HITRATE`), lane on vs off.

### 3.2 One switch instead of eight env vars

- `--expert-fetch off|auto|N` (`common/arg.cpp`, `llama_context_params`, default `auto` only if 3.1 removes the decode tax, else `off`). `auto` picks N from the expert size and the VRAM it can spare (with design A: N = how many uploads one visit may issue, no VRAM).
- Per-model tier limit from the cost model: the crossover against the full upload, computed at load from the expert bytes, the measured rates and the visits per token. Today it is a global 512; Inkling's crossover is ~350.
- Rates measured instead of guessed: re-fit the PCIe and CPU rates online from the worker's real upload times and the cold op's times (an EWMA, the way Strata refines its PCIe share in the first decode windows), starting from a short probe at load. The pinned and mmap paths then need no separate constants.
- Keep only `_TRACE` (PROBE) and one debug override; remove the rest.

### 3.3 Split count of the lane's CPU ops

Count the splits of a lane batch (`GGML_SCHED_COUNT=1`, `GGML_SCHED_DEBUG=2`) with the lane on and off. If the plan op or `ffn_moe_fetch_ids` forms its own split (as the L3 stop op did in half the visits), find out why in `ggml_backend_sched_split_graph` and fix it there: a CPU op whose inputs the next CPU split already copies should join that split. Thread 2 owns the scheduler: coordinate.

### 3.4 Done means

Inkling decode with the lane on is within run noise of lane off; prompt gains kept (Qwen 1.5-1.8x, Inkling >= 1.2x at 130-350 tokens); `--expert-fetch auto` picks per-model limits; KLD vs stock in band; repeat runs identical.

## 4. Thread 2: host overhead, round two

### 4.1 Cheap knobs first (in-process A/B each)

1. `cudaDeviceScheduleSpin` / `Yield` / `BlockingSync` via an env var in `ggml_cuda_init` (set before the context is created). It changes how `cudaEventSynchronize` waits: the ~40 us wake after the downloads.
2. Wait loop: `cudaEventQuery` + `_mm_pause`, then the same with `umwait` on a mapped word the downloads' last copy writes. Check WAITPKG with CPUID first. Unlike part B's done flag, no extra kernel: the flag word is the last bytes of the last download.
3. Profile the ~50 us of scheduler / backend host code per visit (6.7) with the `GGML_SCHED_COUNT` timers; trim what the decode path repeats per split (input loops, event records, graph view setup).
4. Heat read: copy all picks into one device tensor inside the graph, one read per token instead of 48 (~1 ms per token, 6.7).

### 4.2 Gate for the bigger designs: a synthetic token

Extend `toolbag/tests/doorbell` to a token-shaped loop: 48 visits of (GPU head ~300 us of real kernels, ~100 nodes; CPU part ~680 us with 8 threads busy on a matvec, so the power limit is real). Compare:
- (a) today's pattern: graph launch, async copies, event wait, CPU compute, upload;
- (b) one captured graph per token: spin-wait nodes (`__nanosleep` in the loop), the GPU writing x / ids into mapped memory, the CPU writing the cold output into mapped memory that the next head reads, a persistent CPU executor thread waiting with `umwait` (fallback `_mm_pause`);
- (c) a device-side launcher: a small kernel waits on the host flag and launches the pre-instantiated head graph from the GPU (`cudaGraphInstantiateFlagDeviceLaunch`, tail launch). First check that WDDM allows device graph launch at all.

Measure ms per synthetic token and the CPU / GPU clocks during the run (`nvidia-smi` sampling, the CPU's effective clock). Go only if (b) or (c) saves >= 100 us per visit against (a) under load. Report the numbers either way.

### 4.3 If the gate says go (ask Kyle before writing any of it)

A design note in this file first. Scope: decode graphs only (batches <= the tier limit, graph reuse on), a scheduler "token graph" mode that captures every GPU split of the decode graph into one CUDA graph with signal / wait nodes where CPU splits sit, and a CPU executor that runs the CPU splits in order against the doorbells. Constraints to check:
- No op in the decode graph may sync the host. The generic `mul_mat_id` path reads ids to the host: the tier must never hit it in decode.
- LUT and hot store swaps only between tokens.
- `-epf`, the fetch lane (>= 16 tokens, so outside decode) and MTP / DSpark verify (2-token batches: decide in or out).
- A fallback to today's path on any error, with a watchdog like part B's 5 s guard.

## 5. Thread 3: L2 prefetch from SMT siblings (gated experiment)

### 5.1 Why it might work where L3 did not

The 2.2x hot repeat is data in the compute cores' own L2s. Since a core's two hyperthreads share its L2, a reader on core k's sibling thread can pull core k's share of the next visit's experts into the L2 that core k will compute from.

Capacity is 8 x 1.25 MB, minus the activations. Rough ceilings, if the prefetched part runs 2.2x faster:
- **Inkling:** top-1 cold prediction (4.5 MB, 0.56 MB per core) covers ~29% of cold bytes at 65% precision: ~100 us saved per visit, ~5 ms per token (~9%). Top 2 does not fit with headroom.
- **Qwen:** top 4 (7.1 MB) covers ~69%: ~3 ms per token (~10%). But the GPU window per visit is shorter, so only part of it may be read in time.

### 5.2 Design (no new CPU ops)

- **Prediction on the GPU.** In `build_moe_ffn`, the graph runs the next visit's router on this visit's router input (a tiny matmul + top-k on the GPU, next to the current router). The 8 ids become one more small input of the CPU split, copied with the current ids. No CPU planning, no extra CPU split.
- **Static rows.** The cold op hands each compute thread the same row slice of every expert (thread k always gets rows [k R / n, (k+1) R / n)), instead of the dynamic chunk counter. It is a small change in `ggml-cpu-mul-mat-id-cold.c`; measure its own cost first (Strata found static rows alone neutral).
- **Readers on the siblings.** 8 reader threads, each pinned to the SMT sibling of one compute thread. The cold op publishes (expert ids, row ranges) for the next visit at its end and bumps a generation word at its start, so readers stop as soon as the next cold op starts.
- **Affinity.** MSVC OpenMP has no `OMP_PLACES`, so pin the compute threads from inside the cold op's first call (`SetThreadAffinityMask` per `ith`) or build with `GGML_OPENMP=OFF` and use `--cpu-mask` / `--cpu-strict`. Check what either costs before choosing.

### 5.3 Gate (microbench first, `toolbag/bench/l3pf` extended)

8 compute threads on the physical cores with static slices; 8 sibling readers; NVFP4 matvec over 1 / 2 Inkling experts and Q4_K over 3 / 5 Qwen experts, prefetched by the siblings in a 300 us (Inkling) or 150 us (Qwen) window, vs cold from DRAM. Also measure what a sibling still reading when the compute starts costs (shared core). Go only if the prefetched part is >= 1.6x and the model estimate is >= +5% decode. Then build 5.2 behind an env var and run the in-process A/B on both models.

## 6. Order, ownership, conflicts

- Phase 0 first, by one agent; threads 1-3 branch from the merged `inkling2-mini`.
- Thread 1 owns `llama-expert-tier.*`, `llama-expert-hotstore.*`, `server-context.cpp`, `common/arg.cpp` (the flag).
- Thread 2 owns `ggml/src/ggml-backend.cpp`, `ggml/src/ggml-cuda/*`, and the split fix of 3.3 (thread 1 reports the case; thread 2 fixes it in the scheduler).
- Thread 3 owns `ggml/src/ggml-cpu/ggml-cpu-mul-mat-id-cold.c` and a new prefetch file. Its edit in `build_moe_ffn` (the GPU prediction) is small: coordinate with thread 1, which also edits that function.
- Priority if only one agent: Phase 0, then thread 1 (the clearest win: Qwen prompts now, Inkling prompts once 3.1 lands), then thread 2's cheap knobs (4.1), then the two gates (4.2, 5.3).

## 7. Phase 0 report (2026-11-25, done)

- **master fix**: branch `fix-output-sync` (worktree `I:\Kyle_Shepherd\opt-llama-syncfix`) = master e198af39c + 3c88cc2ce (the two `sync_pending = true` lines). The proof did not show the bug on master: Qwen `-ub 128 -b 512 --chunks 4 --expert-tier-max-tokens 512`, Kyle's master build and the fixed build, two runs each, all four identical (`[1]4.0425 [2]5.4565 [3]4.2948 [4]3.6184`). Master has the same unsynced copy in the code, but something there closes the timing window. The fix is harmless; cherry-picking it to master is optional and Kyle's call (`toolbag/tests/fetch_lane/proof_master_sync.sh`).
- **host-overhead**: part A committed (37c6edb59, report 2159bd04b). Part B (done flag, pre-queue) stripped from the scheduler. Its scheduler diff is kept as `toolbag/tests/doorbell/partB-sched.patch`; the 83 lines of CUDA host-flag hooks were not saved (report section 7 and `toolbag/tests/doorbell/doorbell.cu` describe them). Proof that the strip changed nothing: the Inkling KLD base file of the stripped build (`-ub 32 -ehs -1 --expert-sync -1`) is byte-identical to the agent's `ink_pq.kld` and `ink_old3.kld`. The duplicate sync fix was left out of this branch (fetch-lane carries it). PROBE env vars stay inline, marked PROBE.
- **fetch-lane**: committed as e55427642 (sync fix alone), 31471b310 (worker, batch limits, slot-fit fix, tests), c051216f8 (report).
- **l3-prefetch**: report only (6fe2ddd8a); the code is `toolbag/bench/l3pf/l3pf-side-thread.patch`.
- **Merged** into `inkling2-mini` (44a26381d, 789110710, 29059143f), no conflicts. The fetch part reads the device `.scale` copy, and the plan op reads the host cold mask (host-overhead A.3), as intended.
- **Checks on the merged build** (`toolbag/tests/fetch_lane/verify_merged.sh`):
  - **Lane off:** the Inkling KLD base file is byte-identical to part A's.
  - **Lane on (`LLAMA_EXPERT_FETCH=48`, mmap):** two runs give identical chunk values at every size:

| model, batch | chunks [1] [2] [3] | s / pass | cold experts fetched |
|---|---|---|---|
| Qwen 32 | 4.0656 5.5072 4.3231 | 3.85 | 24.8% |
| Qwen 128 | 4.0905 5.5041 4.3072 | 2.13-2.16 | 29.7% |
| Qwen 512 | 4.0581 5.4877 4.3113 | 1.34-1.42 | 28.9% |
| Inkling 32 | 4.5308 3.2570 2.8043 | 9.66-9.84 | 26.2% |
| Inkling 128 | 4.5429 3.2573 2.8147 | 4.91-5.10 | 34.0% |
| Inkling 512 | 4.5524 3.2772 2.8148 | 3.09 | 45.5% |

  - **Not run:** the decode timing A/B against the part-A build. With the lane off the graph and the code path are the same as part A's (no plan op is built below 16 tokens), and the KLD file shows it.
