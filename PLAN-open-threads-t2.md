# Thread 2 report: host overhead, round two (PLAN-open-threads.md section 4)

Branch `host-overhead-2` (from `inkling2-mini` f74c7a68b), worktree `opt-llama/.claude/worktrees/goofy-visvesvaraya-65b175`, uncommitted. Tools: `toolbag/tests/host_overhead2` (knob A/B, exactness, COUNT summary), `toolbag/tests/doorbell/token.cu` (synthetic token).

## 1. What was built (all PROBE, off unless the env var is set)

| knob | env var | where | what it does |
|---|---|---|---|
| 4.1.1 schedule flags | `GGML_CUDA_SCHEDULE=spin\|yield\|blocking` | `ggml-cuda.cu` init | `cudaSetDeviceFlags` before the context (per process only) |
| 4.1.1 in-process wait modes | `GGML_CUDA_EVENT_WAIT=pause\|yield\|block` | `ggml-cuda.cu` event sync | `cudaEventQuery` + `_mm_pause` / + yield / a twin event with `cudaEventBlockingSync` (recorded with every event) |
| 4.1.2 watch | `GGML_SCHED_WAIT_WATCH=1` | `ggml-backend.cpp` copy wait | marker in the last word of the last download, host spins with `_mm_pause` until it changes, then the event sync |
| 4.1.3 trim | `GGML_SCHED_TRIM=1` + `GGML_CUDA_LAUNCH_TRIM=1` | both | the scheduler keeps each split's overlap head; the CUDA backend skips the per-node compatibility check (graph id seen before) and the MUL_MAT consumer map when it only replays a CUDA graph |
| 4.1.4 heat read | `GGML_CUDA_GET_N_SMALL=1` | `batch-get.cu` | many small reads: one gather kernel into a persistent mapped pinned buffer, one sync |
| 4.3 device launcher (section 7) | `GGML_SCHED_DEVLAUNCH=1` | both + `ggml-cuda/devlaunch/` | the GPU launches the next head graph itself when the host writes a flag |
| A/B | `GGML_HO2_AB_FILE=<path>` | both | every knob off while the file exists |
| probes | `GGML_SCHED_COUNT=1` | both | tables split by arm (`ho2_old=0/1`), timers for the event sync, the watch spin, `compute_splits` total, `tensor_get_n`, CUDA `graph_compute` and `cudaGraphLaunch` |

**WAITPKG: not on this CPU.** CPUID leaf 7 ECX bit 5 = 0 on the i9-11900H (`toolbag/tests/host_overhead2/cpuid`). There is no `umonitor` / `umwait` / `tpause`; MONITOR/MWAIT exist but are ring 0 only. The only user-mode waits are a `_mm_pause` spin or an OS wait. So the umwait arm of 4.1.2 and the umwait executor of 4.2 (b) use `_mm_pause` instead.

## 2. Exactness: byte-identical

`toolbag/tests/host_overhead2/exact.sh`: the KLD base files with all knobs on (`GGML_CUDA_EVENT_WAIT=pause GGML_SCHED_WAIT_WATCH=1 GGML_CUDA_GET_N_SMALL=1 GGML_SCHED_TRIM=1 GGML_CUDA_LAUNCH_TRIM=1`) match the files with all knobs off, byte for byte, for Inkling (PPL 2.4776) and Qwen (PPL 3.6291). Inkling with the knobs off also matches `ink_merged.kld` (phase 0). Perplexity does not reuse graphs, so the trim path is also checked by the decode text: Qwen gave the same greedy text in all measured requests of all arms. Inkling's text differs between requests in both arms alike, as in part A (prompt cache paths).

## 3. Knobs (4.1)

In-process A/B per knob (`run_knob.sh`, `ab_inproc.sh` with `AB_VAR=GGML_HO2_AB_FILE`), greedy `req_code.json` (500 tokens), `--expert-sync -1`, rounds old / new / new / old, 6 runs per arm, one GPU-lock hold per block. The blocks ran 11:23-13:15 one after the other and the laptop warmed up through them (Qwen's old arm fell from 35.8 to ~32 t/s), so only the old / new pairs inside one block compare. Same-arm runs swing 5-10%.

### 3.1 Decode t/s

| knob | Inkling old -> new | Qwen old -> new | host time it changes (COUNT) | verdict |
|---|---|---|---|---|
| event wait `pause` (query + `_mm_pause`) | 18.23 -> 18.12 (-0.6%) | 35.82 -> 35.91 (+0.3%) | none: the default wait already spins (`cudaDeviceScheduleAuto`, 1 context on 16 CPUs = spin) | no change |
| event wait `yield` | 17.10 -> 16.84 (-1.5%) | 32.09 -> 32.73 (+2.0%) | none (Qwen event wait 339 -> 334 us) | noise |
| event wait `block` (`cudaEventBlockingSync`) | 17.81 -> 17.52 (-1.6%) | 33.12 -> 31.75 (-4.1%) | - | worse: no-go |
| `watch` (spin on the last download word) | 17.32 -> 16.98 (-1.9%) | 32.43 -> 32.27 (-0.5%) | event sync after the word lands: Inkling 316 -> 3.5 us, Qwen 320 -> 14 us; the whole download wait is unchanged (Inkling 155 -> 165 us) | no-go |
| `trim` (overlap head cached; no per-node check or consumer map when a CUDA graph is only replayed) | 16.44 -> 16.53 (+0.5%) | 33.80 -> 33.41 (-1.2%) | head launch Inkling 136 -> 121 us, Qwen 49 -> 44 us; CUDA `graph_compute` ~50 -> ~40 us per call (~1 ms per Inkling token) | real, below the t/s noise |
| `getn` (heat read: one gather kernel into mapped staging) | 17.77 -> 17.39 (-2.2%; 17.29 -> 17.39 without the first pair, whose old run was a 20.17 boost) | 36.18 -> 35.60 (-1.6%) | heat read per token: Inkling 987 -> 265 us, Qwen 760 -> 306 us | real, below the t/s noise |

`trim` + `getn` together should be worth ~1.7 ms per Inkling token (~3%) and ~0.7 ms per Qwen step (~2%): inside the 5-10% run-to-run swing, so these A/Bs cannot show them; the host timers do. `GGML_CUDA_SCHEDULE` (per-process flags) was built but not run: per-process A/Bs are useless here, and the in-process `pause` / `block` arms cover spin and blocking sync.

### 3.2 What the timers say

Per visit (COUNT, old arms of all blocks; Inkling decode graph 98 splits / ~48 MoE visits, Qwen MTP verify step 86 splits / 39 visits):

| | Inkling | Qwen |
|---|---|---|
| copy inputs (cold-out upload, downloads queued) | 34-41 us | 37-46 us |
| head launch (`graph_compute` of the head part) | 118-136 us | 44-54 us |
| tail launch | 18-21 us | 15-17 us |
| wait for the downloads (GPU head + copies + wake) | 316-340 us | 305-339 us |
| CPU cold split (8 OpenMP threads) | 670-750 us | 600-690 us |
| heat read, per token | 0.99-1.13 ms | 0.76-0.95 ms |

- **Watch.** When the last word of the download lands, the event sync takes 3.5 us (Inkling) / 14 us (Qwen). The CUDA event is not late; the ~40 us "wake" of part A section 6.7 is the copy itself, so spinning on the data has nothing to win.
- **Head launch.** Inkling's costs 2.4x Qwen's (~130 vs ~50 us). Section 6.7's ~130 us was not nsys inflation.
- Thread 3 found the 8 OpenMP threads unpinned, with two on one physical core in 95-99% of decode cold ops (`PLAN-open-threads-t3.md`). The CPU split swings 600-770 us between blocks, which dwarfs every knob here.
- Bias in the per-arm CPU split times: the "new" arm also holds the warm-up request (hot store still filling, more cold experts), so its CPU split reads 25-50 us high on Inkling even for knobs that do not touch the CPU path (`getn`). The t/s columns come from the measured requests only and have no such bias.

## 4. Gate (4.2): synthetic token, `toolbag/tests/doorbell/token.cu`

48 visits per token. Head: N matvec kernels + read-cold + make-x in one CUDA graph; tail: 30 kernels; CPU part: 8 OpenMP threads, ~21-25 MB streamed from a 2 GB array per visit (~620 us under load). Arms: (a) today's calls (upload, head graph, 2 downloads + event, tail graph, `cudaEventSynchronize`); (q) (a) with `cudaEventQuery` + pause; (b) one CUDA graph per token with spin-wait kernels on a mapped host flag, x / ids / cold-out in mapped pinned memory, the host spinning on a doorbell; (c) one graph per visit whose last kernel spins on the host flag and tail-launches the next visit's graph from the GPU. Rounds interleave the arms; GPU clocks by `nvidia-smi`, CPU clock as `% Processor Performance` x 2.5 GHz (`run_token.sh`, `token_clocks.py`).

### 4.1 Gate 1: 100-node heads (host API 83 us per visit, Qwen-like)

`run_token.sh gate1 aqbc 6 40`, 240 tokens per arm:

| arm | ms/token mean (min) | per visit: CPU part / host wait / host API | GPU SM, power, util | CPU eff. clock |
|---|---|---|---|---|
| a today | 48.52 (44.65) | 620 / 306 / 83 us | 1762 MHz, 34.9 W, 40% | 3.73 GHz |
| q query + pause | 48.59 (45.14) | 623 / 307 / 82 us | 1772 MHz, 36.2 W, 46% | 3.71 GHz |
| b one graph (6289 nodes) | 47.07 (43.73) | 614 / 329 / 0; host launch 1.72 ms per token | 1772 MHz, 37.2 W, 92% | 3.87 GHz |
| c device launcher | 45.66 (41.96) | 622 / 326 / 0; launch 60 us per token | 1772 MHz, 37.8 W, 100% | 3.95 GHz |

(c) saves 60 us per visit, (b) 30 us (66 us if its 1.7 ms launch were queued ahead). The spin kernels cost the GPU ~2-3 W and did not slow the CPU part.

### 4.2 Calibration: the head launch cost decides it

Sweep (`gate2.sh`, arm a, N head kernels; the head GPU time stays near 330 us only while the kernels can shrink):

| N | head launch call | host API per visit | head GPU time | ms/token |
|---|---|---|---|---|
| 100 | 42 us | 88 us | 361 us | 53.6 |
| 150 | 59 us | 101 us | 361 us | 55.2 |
| 200 | 81 us | 124 us | 440 us | 60.3 |
| 300 | 110 us | 158 us | 488 us | 55.0 |
| 400 | 130 us | 178 us | 644 us | 67.6 |

N=400 matches Inkling's real host side (head launch 118-136 us, API ~180 us per visit); Qwen (44-54 us) sits at N=100-150, i.e. gate 1.

### 4.3 Gate 2: 400-node heads (Inkling-like)

`run_token.sh gate2 aqbc 6 40` with `TOKEN_HEAD_NODES=400`, stopped by hand after 2.5 rounds because (b) took 22.6 s per token and held the GPU lock:

| arm | ms/token per 40-token segment | mean |
|---|---|---|
| a today | 65.94, 66.22, 66.28 | 66.15 |
| q query + pause | 66.08, 66.83, 65.90 | 66.27 |
| c device launcher | 60.90, 60.39 | **60.65: -5.5 ms per token, -115 us per visit** |
| b one graph (~21000 nodes) | 22639, 22635 | broken: 10 spin timeouts in every token |

Gate 3, the clean repeat (`run_token.sh gate3 ac 6 40`, `TOKEN_HEAD_NODES=400`, 240 tokens per arm, 150 s after the previous hold): (c) wins all 6 pairs.

| arm | ms/token per segment | mean (min) | per visit: CPU part / wait / API (head launch) | GPU | CPU eff. clock |
|---|---|---|---|---|---|
| a today | 69.61 70.61 70.07 71.09 70.69 70.56 | 70.44 (67.11) | 677 / 552 / 237 (170) us | 1764 MHz, 33.6 W, 55% | 2.88 GHz |
| c device launcher | 62.95 62.81 63.39 63.79 64.87 66.58 | **64.06 (60.06): -6.4 ms per token, -133 us per visit** | 674 / 657 / 0 us; launch 73 us per token | 1770 MHz, 35.3 W, 97% | 3.09 GHz |

The CPU ran at a lower clock in this run, so (a)'s calls took longer (head launch 170 us, API 237 us per visit, more than Inkling's ~180 us). Over gates 1-3 the saving of (c) is ~0.6-0.7 x (a)'s API time per visit: 60 us at 83-88 us, 115 us at 178 us, 133 us at 237 us. At Inkling's measured ~180 us that is ~115 us per visit.

### 4.4 Findings

- **Device graph launch works on WDDM** (driver 13020): `cudaGraphInstantiateFlagDeviceLaunch` + `cudaGraphUpload` + a device-side `cudaGraphLaunch(next, cudaStreamGraphTailLaunch)` from a kernel that spins (`__nanosleep`) on a mapped host word. No error in any (c) run; the host launch of the first visit graph is 60 us per token.
- **One big graph with spin nodes is not safe on WDDM.** At 6289 nodes the first launch stalls (12 spin nodes in a row miss the host flag for their full 2.5 s guard) unless the graph is uploaded first. At ~21000 nodes it stalls in every token even after the upload (10 timeouts, flags 1-10). The driver seems to submit a large graph in pieces, and the spinning kernels hold back the later pieces. (b) is out.
- More of the launch call is on the critical path than "the GPU starts ~30 us into the call" (6.7) suggests: (a)'s token time grows with the launch cost even where the head's GPU time is long enough to hide the rest of the calls.
- The host spin on the doorbell (`_mm_pause`) did not slow the CPU part in the bench. The real decode's `watch` arm read +6.6% on the CPU split, but that number has the warm-up bias of 3.2.

### 4.5 Verdict

- **Inkling: go for (c)**, ~115 us per visit (~5.5 ms per token, ~9%) at Inkling's launch cost, above the 100 us gate. Gate 3 repeats it cleanly (6 of 6 pairs, -133 us per visit at a slightly heavier launch cost). Limit: the bench head is ~640 us of GPU time against ~320 us real, so the bench hides more of the host calls behind the GPU than the real decode does; if anything the real gain is larger.
- **Qwen: no-go**, ~60 us per visit at its launch cost (~2.3 ms per verify step, ~6%).
- **(b): no-go** (WDDM stalls on large graphs that hold spin nodes).

## 5. Design note for 4.3 (device launcher, (c)), written before Kyle's OK; built in section 7

Scope: decode graphs only (graph reuse on, batches below the tier limit, the overlap path of `compute_splits`), behind an env var first. For overlap split k (GPU head / tail around CPU split k+1, then GPU split k+2):

1. **CUDA backend:** a split graph the scheduler marks "device-launched" is instantiated with `cudaGraphInstantiateFlagDeviceLaunch` and uploaded once. Device-launchable graphs may hold only kernel, memset and device memcpy nodes on one device: check what the head parts hold; a graph with anything else falls back to today's path.
2. **Launcher kernel** (new, `ggml-cuda`): spins with `__nanosleep` on a word in mapped pinned memory until it reaches k, then `cudaGraphLaunch(next, cudaStreamGraphTailLaunch)`. A 5 s guard writes an error word and launches anyway; the host checks it and falls back to today's path for the rest of the run. The device-side `cudaGraphLaunch` needs `-rdc=true` and `cudadevrt`: a CMake change for `ggml-cuda`, best confined to one small file with its own device link.
3. **Scheduler:** after the tail launch of split k, queue the launcher for split k+2's head instead of launching that head from the host after CPU split k+1. The cold-out upload becomes the head graph's first node: a copy kernel that reads the CPU split's output in the pinned `CUDA_Host` buffer through its mapped address. CPU split k+1 writes its output, then the host writes the flag: no `cudaMemcpyAsync` and no head launch call on the critical path. The downloads of x / ids and their event stay as today (the event is not late, 3.2).
4. **Host work left per visit:** tail launch (~19 us) and the launcher kernel launch (~5 us), both while the GPU runs the head.

Constraints (plan 4.3): no op in a device-launched graph may sync the host (the generic `mul_mat_id` path that reads ids; `ggml_cuda_graph_check_compability` already refuses graphs with it); LUT and hot store swaps only between tokens (the head graphs bake pointers; a swap needs a re-upload); `-epf` uploads stay host-queued on their own stream; MTP / DSpark verify (2-token batches) can use it since their graphs are reused too; the last split of a token launches nothing.

Questions for Kyle (answered 2026-11-25: "build the device launcher for both Inkling and Qwen"): (1) ~9% on Inkling, ~0-6% on Qwen: worth a new pattern in the scheduler and the CUDA backend? (2) `-rdc` and device linking for one file of `ggml-cuda`: acceptable? (3) The spinning launcher holds 1 SM while the CPU part runs (+2-3 W GPU in the bench, no CPU slowdown).

## 6. State

- Nothing committed. The knob code is PROBE only (env vars). Worth keeping: `getn` (heat read -0.5 to -0.7 ms per token) and `trim` (~1 ms per Inkling token), both exact. Drop: `pause`, `yield`, `block`, `watch`, `GGML_CUDA_SCHEDULE`.
- 4.3 built (section 7), behind `GGML_SCHED_DEVLAUNCH=1`.

## 7. Device launcher (4.3), built (2026-11-25, Kyle's OK)

### 7.1 What it does

`GGML_SCHED_DEVLAUNCH=1` (off by default; off while `GGML_HO2_AB_FILE` exists). In a chain GPU split t-2 (head / tail) -> CPU split t-1 -> GPU split t:

- **Scheduler** (`ggml_backend_sched_compute_splits`, `try_devlaunch`): after the tail launch of t-2, it checks split t (same backend; the split between runs on the host thread; not a prefetch split; overlap head > 0; every input is host data made by a host backend, no user input, no host weight) and asks the backend for a device launch of t's head part. After CPU split t-1 it writes flag t. At split t it skips the input copies and the head launch; the downloads for t+1, the tail and the next queue step stay. A guard writes every queued flag on any return path. Not used with `callback_eval`, `GGML_SPLIT_TIMES`, pipeline copies or the sync-copy probe.
- **CUDA backend** (`ggml-cuda.cu`, hooks through the reg's `get_proc_address`: `ggml_backend_cuda_devlaunch_ready`, `_queue`, `_release`): the first chunk of every captured CUDA graph is kept (`ggml_cuda_graph::dl_graph`). `ready()` makes a device-launchable instance of it once (`cudaGraphInstantiateFlagDeviceLaunch` + `cudaGraphUpload`), only when the graph is warm, has one chunk and the same graph id. `queue()` builds once per head (cached while the copies and the slot stay the same) a launcher graph: wait kernel on flag t in mapped pinned memory -> one memcpy node per input (pinned `CUDA_Host` -> device) -> launch kernel that tail-launches the head instance; then it clears the flag and launches the launcher on the stream. Stream order keeps the downloads and the tail behind the tail-launched head.
- **Kernels** (`ggml-cuda/devlaunch/devlaunch.cu`, header `devlaunch.cuh`): the wait kernel (`__nanosleep(256)` loop, 5 s guard on `%globaltimer` -> error word, then the backend stops device launches with a warning) and the launch kernel (device `cudaGraphLaunch(exec, cudaStreamGraphTailLaunch)`, error code to the error word). Built as the static library `ggml-cuda-devlaunch` with `CUDA_SEPARABLE_COMPILATION` and `CUDA_RESOLVE_DEVICE_SYMBOLS` and `cudadevrt` (`ggml/src/ggml-cuda/CMakeLists.txt`); the rest of `ggml-cuda` is compiled as before.
- PROBE counters (`GGML_SCHED_COUNT=1`, server `-lv 4`): `devlaunch queued`, the reason when a head is not queued, per-split host head launch times, and GPU timestamps of "CPU split done -> head done" for both paths.

### 7.2 Engagement and exactness

- Per decode graph: Inkling 44.9 of 48 heads device-launched, Qwen 34.5 of 39 (MTP verify step). Not queued: the first visit (no split before it), one Inkling head that reads `inp_pos` (a user input), and every head during the two warm-up runs after a graph rebuild (~2% of graphs).
- Greedy text: Qwen the same in all 12 A/B requests and the smoke runs, launcher on and off; Inkling with the prompt cache off (`req_code_nocache200.json`) the same on and off.
- KLD base files with the launcher + `getn` + `trim` on (`exact_dl.sh`): byte-identical to the knobs-off files for Inkling and Qwen. Perplexity runs only ~64 graphs (below the 500-graph COUNT print), so whether the launcher engaged there is not shown; the decode text checks above cover it.

### 7.3 Speed

In-process A/B (`run_knob.sh dl`, 3 rounds, 6 runs per arm, `req_code.json`, 500 tokens):

| | old (t/s) | launcher on (t/s) | mean |
|---|---|---|---|
| Inkling | 16.61 17.14 17.66 16.75 17.52 18.25 | 17.03 18.15 18.11 17.35 17.89 17.46 | 17.32 -> 17.67 (+2.0%) |
| Qwen 35B | 31.68 32.51 27.97 31.08 34.07 33.86 | 36.14 36.00 33.44 32.98 35.79 35.31 | 31.86 -> 34.94 (**+9.7%**, every pair) |

Per decode graph (COUNT, the new arm's two warm-up windows left out, see 3.2):

| ms per graph | Inkling old -> new | Qwen old -> new |
|---|---|---|
| whole `compute_splits` | 59.50 -> **56.80 (-4.5%)** | 49.62 -> **45.20 (-8.9%)** |
| CPU split | 33.86 -> 33.10 | 30.15 -> 30.20 |
| head launch + input copies | 7.62 -> 2.20 | 4.17 -> 1.74 |
| launcher queue + tail launch | 0.92 -> 2.52 | 0.69 -> 1.89 |
| wait for head + downloads | 15.49 -> 16.96 | 13.95 -> 10.05 |

GPU timestamps (`%globaltimer`), "CPU split done -> head done" per visit: Inkling host launch 463 us -> device launch 359 us (**-104 us**), Qwen 414 -> 280 us (**-134 us**). The gate (section 4) predicted ~115 us.

Why Inkling gains less in t/s than Qwen: its heads are larger (180-330 nodes against ~50), so the device path from flag to head done is 359 us against 280; the host still spends ~50 us per visit queueing the launcher and the tail before it waits (off the GPU's critical path, but the host waits longer). The CPU split is not slower with the launcher on (Inkling 692 -> 677 us per visit without the warm-up windows; the spinning wait kernel does not cost the CPU part). The Inkling t/s A/B (+2%) is inside the noise of a ~4% effect.

### 7.4 Final configuration

Launcher + `getn` + `trim` together (`GGML_SCHED_DEVLAUNCH=1 GGML_CUDA_GET_N_SMALL=1 GGML_SCHED_TRIM=1 GGML_CUDA_LAUNCH_TRIM=1`) against all off, same A/B method:

| | old (t/s) | all on (t/s) | mean | rounds won |
|---|---|---|---|---|
| Inkling | 19.50 17.56 16.96 17.73 16.52 17.91 | 18.64 18.07 18.69 18.23 18.13 17.75 | 17.70 -> 18.25 (**+3.1%**) | 2 of 3 (round 1's old arm has a 19.50 first-run boost) |
| Qwen 35B | 36.97 35.92 35.34 30.60 34.96 31.59 | 38.99 38.48 34.43 34.72 35.45 34.84 | 34.23 -> 36.15 (**+5.6%**) | 3 of 3 |

Host timers (warm-up windows left out): `compute_splits` Inkling 58.30 -> 56.21 ms per token (-3.6%), Qwen 45.98 -> 43.58 ms per step (-5.2%); the heat read outside it Inkling 1042 -> 196 us per token. Greedy Qwen text the same in all 12 requests.

Recommendation: turn the three on together. Qwen gains ~6-10% (the launcher alone measured +9.7% in 7.3, this block +5.6%; same-arm swings are 5-10% here, so ~6-8% is the honest range), Inkling ~3-5%.

### 7.5 Open

- The launcher is env-only (`GGML_SCHED_DEVLAUNCH=1`); a server flag, and making it the default, are Kyle's call. `getn` and `trim` too: they are PROBE env vars and should become plain code paths (the old paths only kept for the A/B) if kept.
- Inkling heads that read `inp_pos` (one per token) and the first visit stay host-launched. A user input could be copied in by the launcher too (it is final before the graph starts), for one more head per token.
- The host still spends ~50 us per visit on the launcher queue + tail launch before it waits; both run while the GPU works, so they are not on the critical path today.
- Not tested: MTP n_max > 1, hydra heads > 1 in decode, `-epf 0`, the fetch lane together with the launcher (lane batches are >= 16 tokens: no overlap heads in decode, so it should not engage), Linux (the server's CUDA build has no device-launch test yet).
- PROBE code to strip before a commit: the `pause` / `yield` / `block` / `watch` / `GGML_CUDA_SCHEDULE` knobs, the COUNT additions (timers, stamps, reasons), `GGML_HO2_AB_FILE`.
- Tools: `toolbag/tests/host_overhead2/` (`run_knob.sh`, `run_all_knobs.sh`, `after_knobs.sh`, `gate2.sh`, `exact.sh`, `count_summary.py`, `knob_table.py`, `cpuid/`), `toolbag/tests/doorbell/` (`token.cu`, `build_token.cmd`, `run_token.sh`, `token_clocks.py`). Server logs need `-lv 4` for the COUNT tables: the common logger maps ggml INFO lines to verbosity 4 and the server's default threshold is 3.


## 8. Clean-up for the commits (2026-11-26, Kyle: "prepare commits")

The PROBE code is gone; the full probe version is kept as `toolbag/tests/host_overhead2/probe-full.patch` (and the two big files as `probe-ggml-backend.cpp`, `probe-ggml-cuda.cu`). What stays:

- **Heat read** (`batch-get.cu`, `ggml_cuda_get_tensor_n_small`): always on (not with `GGML_CUDA_NO_PINNED`). Up to 1024 reads and 64 KiB: one gather kernel into a mapped pinned buffer that lives as long as the process, one sync, then `memcpy` out.
- **Trim**: always on. The scheduler finds a split's overlap head once per graph split (`ov_cache`); the CUDA backend skips `ggml_cuda_graph_check_compability` for a graph id it saw before (only compatible graphs store their id), and skips the MUL_MAT consumer map when it only replays a CUDA graph.
- **Device launcher**: opt-in, `GGML_SCHED_DEVLAUNCH=1` (section 7), with the `devlaunch queued` site of the existing `GGML_SCHED_COUNT` probe.
- Dropped: `GGML_CUDA_SCHEDULE`, `GGML_CUDA_EVENT_WAIT`, `GGML_SCHED_WAIT_WATCH`, `GGML_HO2_AB_FILE`, the env switches of trim / getn, all COUNT additions (timers, GPU timestamps, reasons, per-split labels, `tensor_get_n` and CUDA `graph_compute` times).

## 9. Remaining overhead, items 1-7 (2026-11-26, Kyle: "step down from 1 to 7")

Starting point (section 7, Inkling, launcher + getn + trim): ~100 us per visit of launch / copy / wake left on the critical path. Probe: GPU timestamps of a device-launched visit (`GGML_DL_PROBE`, removed again), Inkling, per visit: flag seen -> input copies done **8.9 us**, copies done -> head done 348 us (device launch + head work), head done -> downloads done **83-106 us**.

1. **Graph rebuilds: no fix needed.** A temporary probe in `llm_graph_result::can_reuse` (`LLAMA_GRAPH_RESULT_DEBUG=1`, `toolbag/tests/host_overhead2/reuse_why.sh`, removed again) shows the decode graph is rebuilt only when the padded KV length grows (every 256 tokens: 4 times in 1000 Inkling tokens) and at the prompt -> decode switch of a request. The "2% of graphs" of section 7.2 came from the A/B itself (many short requests). Amortized cost ~1% of decode; a coarser KV padding would trade it for attention over more masked cells: not done. Finding for the MTP code (not thread 2's files): the 136-node MTP draft graph of Qwen is rebuilt and re-allocated about twice per verify step (1077 `sched_graph_realloc` lines in 1000 tokens, against 8 for the main graph).
2. **More heads device-launched: done.** The launcher now also copies user inputs (they are final before the graph starts), and it is also queued during a host split whose inputs were not copied ahead: its downloads first, then the launcher, then the wait (the downloads stay ahead of the launcher in the stream). Inkling: 44.9 -> 46.95 of 48 heads per token (the head after the CPU embedding split and the one that reads `inp_pos`); only the graph's first GPU split is left.
3. **Copy node in the launcher: not worth it.** It costs 8.9 us per visit.
4. **Downloads by kernel: done, +3%.** A read into a pinned `CUDA_Host` buffer of at most 256 KiB is now done by a copy kernel that writes the host memory through its device address, on the same stream, instead of `cudaMemcpyAsync`: the stream no longer switches from the compute engine to the copy engine and back. The backend records the device address of every CUDA host buffer it allocates (`ggml_cuda_host_dev_ptr`), so the check costs no CUDA call. GPU time head done -> downloads done 92-106 -> **11 us** per visit. In-process A/B (launcher on in both arms, `d2h_ab.log`):

| | old (t/s) | download kernel (t/s) | mean | rounds won |
|---|---|---|---|---|
| Inkling | 21.21 19.10 19.04 18.73 18.38 19.78 | 21.59 20.13 20.35 19.01 19.66 19.31 | 19.37 -> 20.01 (**+3.3%**) | 3 of 3 |
| Qwen 35B | 36.40 35.71 36.12 35.56 35.95 35.97 | 37.18 37.38 37.07 37.20 37.65 36.15 | 35.95 -> 37.11 (**+3.2%**) | 3 of 3, same text in all 12 |

5. **Pinning the cold-op threads: no-go again.** Thread 3's `GGML_COLD_PIN=1` (thread k -> logical CPU 2k, `SetThreadAffinityMask` from the cold op), applied for this test only, with the launcher and the download kernel on in both arms: Inkling 19.98 -> 19.13 t/s (-4.2%, 5 pairs), prompt 26-41 -> 21-30 t/s. Taking the head launches off thread 0 did not change thread 3's result; stopped before mode 3.
6. **Smaller CPU share** (hot store size, hot set choice, speculative decoding): thread 1's files and configuration, not built here. The CPU split is ~60% of an Inkling token; MTP for Qwen and DSpark for Inkling are the levers that cut visits per token.
7. **One graph per token: not built** (section 4: WDDM stalls on large graphs that hold spin kernels).
