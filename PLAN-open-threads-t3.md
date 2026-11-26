# Thread 3 report: L2 prefetch from SMT siblings (PLAN-open-threads.md section 5), 2026-11-25

Worktree `I:\Kyle_Shepherd\opt-llama\.claude\worktrees\dreamy-knuth-74f0d1`, branch `l2-prefetch` (from `inkling2-mini` f74c7a68b). Nothing committed. Only `ggml/src/ggml-cpu/ggml-cpu-mul-mat-id-cold.c` changed (PROBE + pin experiment, env only, Windows only). 5.2 was not built.

**Verdict: no-go.** In situ the L2-hot ceiling is 1.32-1.46x (Inkling) and 1.57-1.73x (Qwen), and the model estimate is below +5% for both before any costs. Pinning the threads (which the design needs) costs 7% decode on both models by itself.

## 1. Microbench (5.3), `toolbag/bench/l3pf/l2sib_bench.cpp`

8 compute threads pinned one per physical core (logical 2k), static row slices; 8 readers on the SMT siblings (logical 2k+1) read the same slices during a window W, then are stopped (generation word) when the compute starts. Expert shapes: Inkling NVFP4 gate_up 2304x2304 + down 2304x1152 (4.48 MB), Qwen Q4_K gate_up 1024x2048 + down 2048x512 (1.77 MB). Experts rotate through a ~220 MB pool (cold in all caches), all modes interleaved round-robin, 200 visits each, medians. Outputs: `out_l2sib_1.txt` (two full runs), `out_l2sib_diag.txt`, `out_l2sib_hints.txt`. Build: `build_l2sib.bat`, runs: `run_l2sib.sh` (under the GPU lock).

| config | cold | hot repeat | sibling 8-byte touch | sibling runs vec_dot | compute threads touch own slice |
|---|---|---|---|---|---|
| Inkling 1 exp, W 300 | 113-119 us | 1.76-2.0x | 1.20-1.37x | 1.59-1.81x | 1.49-1.79x |
| Inkling 1 exp, W 150 | 113-115 | 1.70-1.85x | 1.28-1.36x | 1.59x | 1.60x |
| Inkling 2 exp, W 300 | 220-231 | 1.59-1.64x | 1.19-1.29x | 1.42-1.44x | 1.51-1.57x |
| Qwen 3 exp, W 150 | 124-142 | 2.0-3.2x | 1.83-2.25x | 2.45-2.48x | 2.69-2.75x |
| Qwen 5 exp, W 150 (67% read in time) | 213-217 | 2.7x | 1.69-1.72x | | |

- Reads of 1 Inkling expert by 8 siblings take ~118 us after the wake; 2 experts ~230 us; Qwen 3 experts ~136 us.
- The plain touch loop (one load per line, also zmm full-line loads, t0) works for Q4_K but gives only 1.2-1.37x for NVFP4; `prefetcht2` is worse than nothing (0.91x). A sibling that runs the real vec_dot works (not root-caused).
- Costs on the shared core: a sibling still reading DRAM during the compute: 0.23-0.32x (3-4x slower); a sibling that starts 30 us late and is not stopped: 0.71-0.95x; a sibling spinning (pause) instead of sleeping: about -8%; a sibling reading only its L2: -2 to -9%. So the readers must stop at once and sleep.
- Clock dependence: in some runs the hot repeat itself fell to 1.25-1.31x for NVFP4 (compute-bound at lower clocks). The bench runs alone at turbo clocks; the real decode runs near base clock with the GPU sharing the power limit. So the bench alone cannot pass Inkling.

## 2. In situ (`GGML_COLD_PROBE`, Kyle's flags, story06 + code06)

PROBE in the cold op: `=1` runs each decode cold op (<= 2 tokens) twice with static rows and times the cold pass A and the L2-hot pass B; `=2` times the normal dynamic pass. Also records `GetCurrentProcessorNumber()` per thread. Script `toolbag/bench/l3pf/run_probe.sh`, outputs `out_probe_1.txt`, `out_pin_1.txt`. The run folder is my own copy of the opt-llama-inkling binaries (same commit, clean) plus my `ggml-cpu.dll`: `build-cuda/bin-ink`.

- **The OpenMP threads are not pinned, and in 95-99% of decode cold ops two of the 8 threads share one physical core.** That is only because no CPU mask is passed by default (see 4.1: `-C` does work).
- Unpinned: Inkling NVFP4 dynamic 26 GB/s, static 20 GB/s; hot repeat B/A only 1.10-1.12x. Qwen Q4_K dynamic 35 GB/s, static 29 GB/s, B/A 1.31-1.35x.
- Pinned (`GGML_COLD_PIN=1`, thread k on logical 2k, 0% shared): Inkling dynamic 29 GB/s, static 32 GB/s, **B/A 1.32-1.46x**; Q8_0 layers B/A 1.33x. Qwen dynamic/static ~33 GB/s, **B/A 1.57-1.73x**.

## 3. Model estimate

- Inkling: cold bytes ~445 MB per token (2.07 cold picks x 4.48 MB x 48 visits), ~15-17 ms of a ~52 ms token. A perfect prefetch of the top-2 prediction (48% of cold bytes, 18.1) at the pinned ceiling 1.4x saves ~2 ms = ~4%; top-1 (29%) ~2.4%. This is before the reader costs in section 1 and before the pinning loss below. **Fails both bars** (< 1.6x, < +5%).
- Qwen: ~250 MB cold per token, ~7.6 ms of ~29 ms. Top-4 (69% of cold bytes, ~85% of it readable in a 150 us window) at 1.65x saves ~1.8 ms = ~6% ceiling before costs; MTP verify steps pick for 2 tokens, whose recall was not measured. Realistically +2-4%, and the pinning loss is larger.

## 4. Pinning end to end (in-process A/B, `ab_inproc.sh` with `AB_VAR=GGML_COLD_PIN_AB_FILE`, `--expert-sync -1`, story06, 4 runs per arm)

| | not pinned | pinned (thread k -> logical 2k) |
|---|---|---|
| Inkling gen t/s | 19.29, 19.77, 19.31, 19.22 | 18.19, 18.06, 17.87, 18.06 (-7%) |
| Qwen gen t/s | 33.79, 33.29, 34.57, 33.73 | 31.78, 31.74, 31.19, 31.22 (-7%) |

Qwen text identical in all runs (Inkling story06 text differs between runs of the same arm too, so that check says nothing there). The cold op gets faster when pinned, but decode gets slower: the cost is elsewhere (probably thread 0, the decode thread that also does the CUDA calls, pinned to logical CPU 0 where most interrupts land). Not root-caused.

Pin variants, Inkling, same A/B method, 1 round (2 runs per arm; `run_pin_modes.sh`, `out_pin_modes.txt`):

| `GGML_COLD_PIN` | placement | not pinned | pinned | change |
|---|---|---|---|---|
| 1 (above, 2 rounds) | thread k -> logical 2k | 19.40 mean | 18.05 mean | -7% |
| 2 | as 1, thread 0 may use both logicals of core 0 | 19.73, 19.49 | 20.31, 18.35 | -1.4% (noise) |
| 3 | threads 1-7 -> logical 2k, thread 0 free | 19.80, 19.13 | 19.62, 18.95 | -1% |
| 4 | thread k -> logical 2k+1 (CPU 0 free) | 18.71, 19.70 | 17.71, 18.96 | -4.5% |

No variant gains, so I did not run the Qwen A/B for 2-4. The loss shrinks the less thread 0 (the decode thread, which also makes the CUDA calls) is constrained. The cold op gain (~10%, ~1.5 ms per Inkling token) is used up elsewhere, most likely in the GPU-side host work of thread 0 and in prompt CPU splits (prompt t/s was lower pinned in most pairs). Not root-caused.

### 4.1 `-C` / `--cpu-strict` already place the threads

Earlier in this report I said the server never passes a CPU mask. That was wrong: `common_init_from_params` calls `common_threadpools::init` (`common/common.cpp` ~1445), which builds a ggml threadpool from `cpuparams` and attaches it, and with `GGML_OPENMP=ON` `ggml_graph_compute` applies `workers[ith].cpumask` in every parallel region (`ggml-cpu.c` ~3562). With `--cpu-strict 1` each worker takes the next CPU of the mask. Checked with `GGML_COLD_PROBE=2` (`run_cmask.sh`, `out_cmask.txt`):

| flags | shared core | cold op rate |
|---|---|---|
| none (default) | 95-99% | 26 GB/s |
| `-C 0x5555 --cpu-strict 1` | 0% | 32-37 GB/s |
| `-C 0xaaaa --cpu-strict 1` | 0% | 31-37 GB/s |
| `-C 0x5555 --cpu-strict 0` | 0% | 35-36 GB/s |

(Those three runs send no warm-up before `--expert-sync -1` freezes the hot set, so they carry ~13 MB per call and their t/s, 12-13, is not comparable to the A/B. They only show the placement.) So the placement needs no new code: one flag pair, and `-C 0x5555 --cpu-strict 0` (threads restricted to one logical per core but free to move between those 8) is the closest to `GGML_COLD_PIN=1`. Its end-to-end cost was not A/B'd in process (a flag cannot switch between requests), but `GGML_COLD_PIN=1` restricts the same threads the same way and lost 7%.

## 5. Recommendation

- **L2 prefetch (thread 3): drop.** Do not build 5.2.
- **Pinning: not now.** No placement gains end to end; the best ones are within noise (-1%). Kyle can try `-C 0x5555 --cpu-strict 0` on his own server if he wants, but I expect at best no change. A follow-up worth more than either: find what pinning slows down outside the cold op (per-split host time with `GGML_SPLIT_TIMES`, thread 0 vs workers), since the cold op itself does get ~10% faster.
- **Code in `ggml-cpu-mul-mat-id-cold.c` (uncommitted):** keep nothing in the branch. The `GGML_COLD_PROBE` PROBE is the useful part (in-situ GB/s, hot-repeat ceiling, shared-core rate); I suggest saving it as a patch in `toolbag/bench/l3pf` (like `l3pf-side-thread.patch`) and dropping it and `GGML_COLD_PIN` from the tree. Kyle's call; no commits made.
- Tools: `toolbag/bench/l3pf/` `l2sib_bench.cpp`, `build_l2sib.bat`, `build_t3.ps1`, `run_l2sib.sh`, `run_probe.sh`, `run_pin.sh`, `run_pin_modes.sh`, `run_cmask.sh`, `with_gpu_lock_poll.sh` (with_gpu_lock.sh with a `LOCK_POLL_S` poll interval), outputs `out_l2sib_*.txt`, `out_probe_1.txt`, `out_pin_1.txt`, `out_pin_modes.txt`, `out_cmask.txt`.
