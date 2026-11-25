# AVX-512 NVFP4 x Q8_0 dot product for the CPU experts (2026-11-25)

Worktree `I:\Kyle_Shepherd\opt-llama\.claude\worktrees\dreamy-knuth-74f0d1`, branch `l2-prefetch` (from `inkling2-mini` f74c7a68b). Not committed. Follows from `PLAN-open-threads-t3.md`: in real decode the Inkling cold op is compute-bound (26 GB/s in situ, the DRAM gives ~39), so a faster kernel cuts the critical path directly. Q4_K requantization was not done (lossy, Kyle).

**Result: Inkling decode +7.7% (story06) / +9.8% (code06), in-process A/B; KLD in the same band as the old kernel.** Qwen is not affected (its experts are Q4_K).

## 1. The kernel (`ggml/src/ggml-cpu/arch/x86/quants.c`)

`ggml_vec_dot_nvfp4_q8_0` and `ggml_vec_dot_nvfp4_q8_0_x2` (the cold op's 2-token kernel) had only AVX2 paths: per 64 weights, 128-bit shuffles and unpacks, 4 scalar UE4M3 lookups, 2 fp16 conversions, and scale vectors built with set1 per 32 elements. The new path (built when `__AVX512VBMI__` and `__AVX512VNNI__` are defined, as in Kyle's build), per 64-weight block:
- `vpermq` + `vpmultishiftqb`: each nibble into its own byte, already in Q8_0 element order (element 16s + j = low nibble of `qs[8s + j]`, 16s + 8 + j = high nibble). Same pattern as the existing `pq2_0` kernel in this file.
- `vpermb` with an 8-periodic |E2M1| table gives |w| (the junk upper bits do not matter); `vptestmb` on bit 3 gives the sign, which negates the Q8_0 bytes (`vpsubb` under mask; Q8_0 values are within +-127).
- One `vpdpbusd` (u8 |w| x s8 y) gives 16 sums of 4 products; sub-block s is lanes 4s..4s+3. Convert, and one FMA with a 16-lane scale vector (the 4 `UE4M3 x dy` products, same table and same float products as before).
- Two blocks per iteration with two accumulators; the x2 kernel decodes once for both rows.

A batched-scale variant (UE4M3 decode by bit math for 4 blocks, 8 fp16 in one `vcvtph2ps`) was measured and dropped: 10.1 vs 11.2-13.1 GB/s at 2304 columns, even at 1152 (`toolbag/bench/nvfp4/out_v1v2.txt`).

## 2. Correctness

`toolbag/bench/nvfp4/nvfp4_check.cpp`: ggml's `vec_dot` against a double-precision scalar reference of the generic kernel, on quantized weights and on raw random blocks (every scale byte incl. subnormals, 0x7F and bit 7, every nibble). Max |got - ref| / sum|terms|: new 0.85-0.88e-8 (quantized), 2.6-2.8e-8 (raw); old AVX2 1.4e-8 / 3.6e-8. The x2 kernel is not exported; KLD covers it (perplexity at `-ub 32` uses it).

KLD, Inkling, `ppl_text.txt -c 512 --chunks 4 -ub 32` (`toolbag/tests/host_overhead/kld.sh`):

| run | base | mean KLD | max KLD | same top |
|---|---|---|---|---|
| old kernel, repeat | old, `-ehs -1 --expert-sync -1` | 0.000000 | 0.000054 | 100% |
| old kernel, x2 off (`GGML_CPU_NO_NVFP4_X2`) | same | 0.000000 | 0.000054 | 100% |
| new kernel | same | 0.002980 | 0.338 | 98.53% |
| new kernel, x2 off | same | 0.003337 | 0.183 | 98.24% |
| old kernel, tier | stock (`-ehs 0`) | 0.003316 | 0.168 | 98.53% |
| new kernel, tier | stock (`-ehs 0`) | 0.003251 | 0.265 | 98.14% |

The old kernel's two paths are bit-identical, so any other summation order gives a non-zero KLD on this looped model (rounding flips expert picks over 48 visits; earlier plans saw the same: PPL swings from ulp changes, fetch lane 0.0035 vs 0.0033 against stock). Against the fixed stock reference the old and new kernels are in the same band (0.0033 vs 0.0033), and the unit test shows the new kernel is at least as close to the exact result.

## 3. Speed

| | old AVX2 | new AVX-512 |
|---|---|---|
| one thread, data in L2 (`nvfp4_check`, 2304 / 1152 cols) | 8.3-10.2 / 7.8-9.5 GB/s | 11.2-15.1 / 9.9-14.1 GB/s |
| 8 pinned threads, hot repeat, 1 / 2 experts (`l2sib_bench`) | 65-72 / 59 GB/s | 108 / 85 GB/s |
| 8 pinned threads, cold from DRAM (bench alone, turbo) | 38-40 GB/s | 40-41 GB/s |
| in situ cold op, decode (`GGML_COLD_PROBE=2`) | 26.1-27.2 GB/s | 32.1-32.7 GB/s |

The single-thread numbers swing with the clock (old 8.3-10.2 between runs); interleaved runs (`out_v1v2.txt`) give new/old 1.3-1.6x.

Decode, in-process A/B (`ab_inproc.sh`, `AB_VAR=GGML_NVFP4_AB_FILE`: old = AVX2 while the flag file exists, switched in the cold op every 256 calls), Kyle's Inkling flags + `--expert-sync -1`, rounds old/new/new/old x 2 (`toolbag/bench/nvfp4/out_ab_1.txt`):

| request | old (AVX2) gen t/s | new (AVX-512) gen t/s | change |
|---|---|---|---|
| story06 (700 tok) | 19.85, 19.65, 18.99, 19.51 (19.50) | 21.16, 21.06, 20.51, 21.25 (20.99) | +7.7% |
| code06 (500 tok) | 18.39, 17.99, 18.52, 18.09 (18.25) | 21.02, 20.43, 19.23, 19.42 (20.03) | +9.8% |

Every new run is faster than every old run of the same request. Prompt t/s (35-50-token prompts) also rose in every pair (old 28.8-33.7, new 32.9-40.0).

## 4. What was committed

- The AVX-512 kernels in `quants.c`, as an `#elif` branch before the AVX2 path in both functions, no runtime switch. Output is bit-identical to the measured version (same check-tool errors). The version with the A/B switch (env `GGML_NVFP4_AVX2`): `toolbag/bench/nvfp4/nvfp4-avx512.patch`.
- Not committed: everything in `ggml-cpu-mul-mat-id-cold.c` (the thread 3 probe, the pin experiment and the `GGML_NVFP4_AB_FILE` hook), saved as `toolbag/bench/l3pf/t3-cold-probe-pin.patch`. To A/B again, apply both patches.
- Not done: other NVFP4 consumers on the CPU (none in Kyle's Inkling decode besides the cold op); ARM / AVX2-only machines keep the old path; a prompt-time A/B with large batches (the cold op's x2 path) beyond the KLD run.

Tools: `toolbag/bench/nvfp4/` (`nvfp4_check.cpp`, `build_check.bat`, `run_check.sh`, `run_ab.sh`, `run_kld_diag.sh`, `run_kld_stock.sh`, `run_v1v2.sh`, outputs `out_*.txt`).
