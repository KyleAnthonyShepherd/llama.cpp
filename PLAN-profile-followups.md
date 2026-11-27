# PLAN - Profile follow-ups after the merged threads (2026-11-27)

Four follow-ups Kyle asked for after master = inkling2-mini + the hot store fix (f83eff3a8): the GPU head of both
models since the unsloth CUDA ports, the CPU split outside the matvec, the rebuilds of Qwen's MTP draft graph, and a
DSpark / MTP re-test on Inkling. Laptop (RTX 3060 Laptop 6 GB, i9-11900H). Scripts and raw logs:
`toolbag/tests/followups/` (gpu_prof.sh, gpu_launch.sh, cpu_prof.sh, mtp_ab.sh, mtp_accept.sh, dspark.sh,
nsys_mmvq.py, nsys_gapcause.py, probes.patch); captures in `toolbag/bench/inkling2/out/` (nsys_i_b, nsys_q_b, ig, qg).

Flags: Inkling = Kyle's Inkling command (`-ubg 32 --expert-heat-decay 0.98`), Qwen = Kyle's Qwen command (MTP n_max 1),
2000-token greedy code request (`req_code2k.json`) for the captures.

## 1. GPU head

**Kernel time per token** (Nsight, node-level graph trace, 8 s decode windows):

| | Inkling 2 Mini | Qwen3.6-35B-A3B (per verify step) |
|---|---|---|
| step | 61 ms under the profiler (47.6 ms with graph-level trace) | 42 ms (1.86 tokens) |
| kernels per step | ~5,700 | ~2,200 |
| kernel time | 25.8 ms | 17.1 ms |
| GPU busy | 42% | 43% |
| matvec (mmvq + mmvf) | 15.9 ms (62% of kernels) | 12.5 ms |
| everything else | 9.9 ms in ~5,000 small kernels | 4.6 ms |

The GPU is busy well under half of each step, so its kernels are not the critical path on either model. The rest is
the CPU split (section 2) and host launch work.

**Matvec bandwidth (Inkling, from the GGUF shapes, ~300 GB/s practical on this card):** LM head Q8_0 492 MB in
1.89 ms = 260 GB/s; attn q / gate / output Q8_0 7.5 MB in 30-32 us = 230-250 GB/s; k / v Q8_0 2.5 MB in 12.9 us =
194 GB/s; attn_rel 0.94 MB in 5.8 us = 162 GB/s; hot NVFP4 experts (576x8 grid, 8 slots, ~71% hits) ~215 GB/s.
Qwen: LM head Q6_K ~280 GB/s. The big matvecs are within 15-25% of peak; the small ones (k, v, rel) lose most,
which is launch and tail time, not the math. Upside at full bandwidth: ~2 ms per Inkling token.

**Small kernels (Inkling, per token):** concat_cont 545 (0.9 ms), rms_norm 511 (1.0 ms), add 485 (0.8 ms),
cpy_scalar 302 (0.6 ms), get_rows 232, mmvf f32 small 340 (1.4 ms), ssm_conv 191, tanh_mul_addsub 191, scale 194,
clip_rows 143, repeat 163, soft_max 119. Most run 1-2 us, so the count is the cost. They come from 48 visits x
(short convs, attn res blocks, clipped q/rel, depth mix). Fusion of the per-visit chains (norm + conv concat + add) is
the GPU-side lever, ~3-5 ms of the 9.9.

**Host side (graph-level trace, real launch cost; node-level tracing inflates cudaGraphLaunch to ~240 us):**

| per step | Inkling | Qwen |
|---|---|---|
| cudaGraphLaunch | 97 x 64 us = 6.2 ms | 85 x 46 us = 4.0 ms |
| cudaMemcpyAsync (main thread, pinned) | 48 x 33-57 us = 1.6-2.7 ms | 85 x 22-37 us = 1.9-3.1 ms |
| cudaLaunchKernel | 1.2 ms | 1.8 ms |
| host waits on GPU (event / stream sync) | 16.7 ms | 11.3 ms |

Graph launches are 13% of an Inkling token and ~10% of a Qwen step on this WDDM laptop. The device launcher
(`GGML_SCHED_DEVLAUNCH=1`) halves the host launches (44 per Inkling token in its capture; CUPTI cannot see the
device-launched graphs themselves) and is why it measured +3-5% / +6-10%. The pageable expert uploads (Inkling
~7 per token, 16.5 MB; Qwen ~10 per step) all run on the background swap threads, not the main thread: not on the
critical path.

## 2. CPU split, per op

Temporary probe `GGML_CPU_OP_TIMES=1` in ggml-cpu.c (`probes.patch`): each node's wall on thread 0 from its start to
the end of its barrier, plus every thread's own compute time; graph entry to thread start and end to return.

**Inkling, one CPU split (48 per token):** 313-347 us = thread pool start 5.5-8.4 us + nodes 302-337 us + end
1.2-1.9 us. Nodes: NVFP4 cold matvec 1.8 calls x 105-123 us = 188-221 us; Q8_0 cold matvec (layers 20-23,
gate_up and down) 0.16 calls x 605-618 us = 99-101 us per split average; MUL 5.3, fused SCALE 7.0, REPEAT 1.7,
GET_ROWS 1.0 us. Load balance is good (slowest thread within 4% of the mean). The matvecs are 95% of the split.

So the "~5.7 ms per token that is not the matvec" of PLAN-nvfp4-cpu-kernel.md section 5 was mostly matvec after all:
that count had 4 Q8_0 calls per token, there are 8 (gate_up and down of 4 layers, 4.7 ms per token, not 2.1), and the
NVFP4 calls take 105-123 us in the graph, not 97. What really is not the matvec: ~15 us of small ops and ~8 us of
thread pool start / end per split = ~1.1 ms per token, plus 25-60 us per split of copies and syncs around the graph
(GGML_SPLIT_TIMES CPU 406 us per split vs graph 343-382 us) = 1.2-3 ms per token. None of these is big enough for a
project; a pooled spin-wait start would win ~0.3 ms.

The Q8_0 layers cost 4.7 ms of ~16 ms CPU for 4 of 48 visits. Weighting the hot store by bytes does not help (a Q8_0
slot also costs twice the VRAM); only a smaller quant of those 4 layers would.

**Qwen, one CPU split:** 389-393 us = start 6.9-7.3 + nodes 377-381 + end 1.7-1.8. Q4_K cold matvec 2.6 calls x
127-129 us = 331-335 us (85%); Q6_K cold 12 us; GLU 4 us. Plus a plain `MUL_MAT_ID q4_K n8` of 363-370 us about
3 times per verify step: the MTP head's layer (blk.40) experts run on the CPU in the draft context, which has no hot
store. ~1 ms per step (~4%): a lead for later (give the draft context the target's hot store, or keep blk.40's
routed experts in a small VRAM cache).

## 3. Qwen MTP draft graph rebuilds (fixed, branch `mtp-catchup-merge`)

Cause: per verify step the draft context ran two decodes, the catch-up of the verified rows (no outputs) and the
draft step (one output). `llama_context` only reuses the graph it ran last, so the two alternated and both were
rebuilt every time (counted: 2,800 draft calls, 2,800 graphs built in a 2,700-token session).

Fix: the catch-up rows of a one-sequence batch are kept (the `--spec-draft-chain` keep path, now also used without
the chain) and go out in front of the first draft step, in the same decode. Rows that do not continue the draft
cache, other sequences, and anything kept when the slot state is saved (`common_speculative_flush`, called from
prompt_save, slot_state_capture and save_slot_draft) are written with the old separate catch-up. Hydra with several
running heads is unchanged (keep needs one sequence in the batch). `LLAMA_MTP_NO_MERGE=1` restores the old path.

Result: 1,400 draft calls, 303-341 built (78% reused; the rest are the 2- vs 3-token shape switches when acceptance
flips). Acceptance unchanged on fresh servers (story at 0.6: 0.749 / 0.736 / 0.741 / 0.728 for old / new /
new without graph reuse / old without reuse). Speed, Kyle's Qwen flags with hydra 4, 3 rounds alternating:
2000-token greedy code 50.3 / 46.4 / 46.7 vs 47.2 / 47.4 / 47.2 t/s; story 0.6 44.9 / 41.8 / 42.4 vs
42.7 / 43.3 / 43.6; 500-token greedy 45.4 vs 49.4 and (earlier round) 48.9 / 44.1 vs 52.3 / 47.0. About +1-2%
leaving out the first (cold) old round: within the noise, as expected for one small draft decode per step. Greedy
text differs from char 292 on (a different draft batch shape changes the verify batch, then an ulp tie flips).

## 4. DSpark and MTP on Inkling

Inkling 2 Mini has no MTP head (no nextn tensors or keys in the GGUF), so only DSpark. Current build, Kyle's Inkling
flags + `GGML_SCHED_DEVLAUNCH=1 --expert-fetch auto`, 2 rounds:

| | greedy code | code 0.6 | story 0.6 |
|---|---|---|---|
| plain | 22.87 / 21.91 | 22.76 / 23.14 | 22.54 / 23.39 |
| DSpark n_max 1 | 23.19 / 21.50 (acc 78 / 69%) | 21.38 / 21.82 (64 / 69%) | 20.33 / 20.71 (45 / 48%) |
| DSpark n_max 2 | 23.31 / 21.98 (61 / 56%) | 22.83 / 23.70 (56 / 62%) | 18.64 / 18.39 (33 / 32%) |

Plain decode is now 22-23 t/s (it was 17-19 when DSpark won +7-10% on code). DSpark is flat on code and loses 6-20%
on prose: the per-token cost dropped, but a 2-3 token verify still pays the CPU experts of every token. Keep it off.

## 5. What is left, largest first

1. Make the device launcher the default once it has run a while in Kyle's own use (6 ms of host launches per
   Inkling token, 4 ms per Qwen step; it already measured +3-10%).
2. Fuse the per-visit small-kernel chains on Inkling (~5,000 kernels, 9.9 ms per token; ~3-5 ms reachable).
3. Qwen: the MTP layer's experts on the CPU (~1 ms per step, ~4%).
4. Smaller matvecs (k, v, rel) at 160-195 GB/s vs 230-260: ~1-2 ms per Inkling token.
5. CPU split outside the matvec: ~1 ms + 1-3 ms of copies per Inkling token; no single item over 0.5 ms.
