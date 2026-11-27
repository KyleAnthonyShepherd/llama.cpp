# Plan: MoE micro-batch overlap (one token's GPU head beside another token's cold experts)

Written 2026-11-25 for one agent. Worktree: make a new one from `inkling2-mini` (e.g. `opt-llama-mbatch`, branch
`moe-microbatch`). Rules as in PLAN-open-threads.md section 0: in-process A/B (`ab_inproc.sh`), the KLD base file
check, `toolbag/bench/inkling2/with_gpu_lock.sh` for every build and GPU run, `--expert-sync -1` for a fixed hot
set, no commits without Kyle's OK, tools in `I:\Kyle_Shepherd\toolbag`, ASCII and short plain comments.

## 0. Related gates already run (2026-11-25, no code in the tree)

- **Zero-copy GPU share of the cold experts** (`toolbag/bench/zerocopy`): the GPU reads pinned host memory at the DMA
  rate (~12 GB/s from 8 blocks), but CPU and GPU share a ~40 GB/s DRAM cap 1:1 (together: CPU 31-32, GPU 8-8.5).
  Worth <= 1-2 ms per Inkling token: dropped.
- **Fetch-and-keep across Inkling's loop passes** (`toolbag/bench/inkling2/loop_reuse.py`): 40-48% of pass 2/3 cold
  picks repeat an earlier pass, but that is ~13% of cold bytes; a perfect predictor nets -18 MB per token: dropped.
- **After the merges of 2026-11-26** (AVX-512 kernel, device launcher, download kernel): an Inkling token is ~2/3 GPU
  time (`GGML_SPLIT_TIMES`: GPU 32.6 ms, CPU 16.7 ms, synced). The cold part per visit is now well below the head,
  which makes section 2's catch worse: run the phase 0 gate with today's numbers before any code.

## 1. Idea

A decode step with 2+ tokens (Qwen MTP verify = 2 tokens with one draft, DSpark verify, hydra heads) runs every MoE
layer as: GPU head (attention, router, hot experts; the hot tail already overlaps the cold op), then the CPU cold
op for all tokens, then the next layer. While the CPU computes the cold experts, the GPU is idle after its tail;
while the GPU runs the head, the CPU is idle.

Split the batch into two micro-batches A (first tokens) and B (the rest) and interleave them per layer:

```
GPU:  hA(L) | hB(L)        | hA(L+1)      | hB(L+1) ...
CPU:        | cA(L)        | cB(L)        | cA(L+1) ...
```

- hB(L) needs B's output of layer L-1 (done: cB(L-1) ran before cA(L)) and A's K/V of layer L (hA(L) is earlier
  on the same stream). It does not need cA(L), so it can run beside it.
- hA(L+1) needs cA(L) and runs beside cB(L).
- Exact: same math as the joint batch, each token's rows go through the same ops, so the output should match the
  joint batch bit for bit or within KLD noise (kernels may pick other paths for a smaller batch).

## 2. Cost model and the catch (read before building)

Per layer visit, with h = GPU head time for one micro-batch (including the host launch work on the critical path),
c = cold op time for one micro-batch, h2/c2 = the same for the joint batch:

- joint now: about `h2 + max(c2, hot tail) + merge`
- split: about `max(hA + hB, cA + cB)` when the two chains balance

The head does NOT get cheaper when split: at decode sizes it is bound by weight reads and kernel launches, so
`hA + hB ~ 2 * h2`. The cold op does split (it is compute-bound for NVFP4, near-linear in tokens). So the split
wins only when the cold op is a large share of the visit, roughly `c2 > h2` for 2 tokens.

Rough numbers from thread 3 (`PLAN-open-threads-t3.md`), 1-token decode:
- Inkling: cold ~15-17 ms of ~52 ms over 48 visits -> c ~0.33 ms, rest ~0.75 ms per visit.
- Qwen 35B: cold ~7.6 ms of ~29 ms over 40 layers -> c ~0.19 ms, rest ~0.53 ms per layer.

With those, a 2-token split loses for both models (`2 * 0.75 > 0.75 + 2 * 0.33` for Inkling). Faster cold kernels
make it worse, not better: they shrink c. What makes it better: less host overhead and GPU time per head (thread 2),
larger verify batches (DSpark, hydra: 4-8 tokens, where c grows with tokens and h barely does), or a micro-batch
head that is cheaper than the joint head (it is not, at these sizes).

"Rest" above is not all GPU head: it also holds host gaps, the LM head and sampling. Phase 0 measures the real per
visit h, h2, c, c2 before anything is built. Kyle's expectation is that Inkling gains once the cold kernels land;
the gate must be re-run then, since it can flip either way.

## 3. Phase 0: the gate (no model code)

1. Per visit timeline for Qwen 35B (MTP, 2-token verify steps) and Inkling (1, 2, 4 and 8-token batches via
   `llama-batched-bench` or a fixed DSpark run): nsys (`toolbag/bench/inkling2/nsys_gaps.py`) plus
   `GGML_SCHED_COUNT=1`. Report per visit: GPU busy time of the head split and of the tail, host time before the
   head launch, cold op time, idle GPU time while the cold op runs, idle CPU time while the head runs.
2. Fill the model above for 2 and 4-token micro-batches (A = first half). Also the uneven split (A = 1 token) for
   2-token Qwen verify steps.
3. Upper bound check without model changes: time a 2-token batch against two back-to-back 1-token batches of the
   same positions. If `T(1) + T(1)` is not well above `T(2)`, the heads are too expensive to duplicate.
4. Gate: predicted >= +8% decode on Qwen MTP or on Inkling at its real verify size. If not, write up the numbers and
   stop. Re-run this phase after the kernel work and after thread 2 lands.

## 4. Phase 1: scheduler lookahead launch (ggml-backend.cpp, generic, off by default)

Today `ggml_backend_sched_compute_splits` runs splits in order on one host thread; a CPU split blocks the host, so
the next device split cannot start until the CPU split ends. Only the current device split's tail is launched early
(`ggml_backend_sched_overlap_head`).

Add: before computing CPU split k, if split k+1 is a device split and none of its inputs is produced by split k
(check `inputs[j]` against split k's nodes, following `view_src`, like `ggml_backend_sched_overlap_head` does), copy
its inputs and launch it async, then compute split k. Mark it so the main loop skips the launch later. Keep the
existing tail overlap. Details to get right:
- input copies of k+1 that come from earlier CPU splits are uploads from host memory that is not reused by split k
  (the allocator assigns CPU split buffers; check reuse with `GGML_SCHED_DEBUG`, or give lookahead inputs their own
  copy slots).
- events: split k+2 (the next device split) waits on the uploads of split k's output as today.
- the host launch time of split k+1 now sits on the CPU chain (the host thread is thread 0 of the CPU pool). Measure
  it; if it matters, launch from a second host thread fed by a queue (the CUDA calls are thread safe per stream).
- env `GGML_SCHED_LOOKAHEAD=1` first, a flag later.

Test without a model: a toolbag test graph with alternating GPU and CPU splits where split k+1 does not depend on
split k; check output equality and that the GPU split runs during the CPU split (nsys).

## 5. Phase 2: interleaved graph for one model (Qwen 3.6 35B first: MTP pays today)

In the layer loop (`src/models/qwen35moe.cpp`), when the ubatch qualifies (tier path, 2..N tokens, one sequence,
flag on), build each layer twice, A then B, and `ggml_build_forward_expand` in the order hA, cA, hB, cB so the
splits come out as GPU, CPU, GPU, CPU per layer. Needed:
- token slices of the per-ubatch inputs: embeddings rows, positions, out ids, KV write indices, the KQ mask rows
  (B's rows still see A's positions), the MoE router inputs. Views where possible, separate small inputs otherwise.
- full attention layers: hA writes A's K/V before hB reads; same stream, so order is enough. Check that the KV
  write for B does not alias A's write view.
- gated delta net layers (3 of 4 in Qwen 3.6): B's initial conv and recurrent state must be A's final state of that
  layer, not the cache. Thread `build_layer_attn_linear` / `build_rs` so B takes A's output state tensors, and only
  B's final state is written back. This is the main model-specific work.
- the cold op and the tier memo per micro-batch: the tier split, hot store heat and the fetch lane plan must see
  each micro-batch as its own visit (heat counts must not double count; check `llama_expert_tier_*` memo keys).
- the MTP head and the LM head run once on the joined output (concat of A and B rows) or per micro-batch; pick
  whichever keeps the outputs in token order.

Check: tokens and logits identical (or KLD within the base file noise) against the joint batch for the same prompt,
MTP acceptance unchanged.

## 6. Phase 3: measure and decide

- In-process A/B (env switch read per graph build), Qwen 35B with MTP on the story and code prompts, 4 runs per arm,
  decode t/s and per-step time split by accepted length.
- Report against the phase 0 model. Keep it only if >= +5% decode with no regression on 1-token steps (the path must
  not activate for them).

## 7. Phase 4: Inkling (after the cold kernel work)

Re-run phase 0 for Inkling with the new kernels at its real verify sizes (DSpark). If it passes, port phase 2 to
`src/models/inkling2-loop.cpp`: looped layers mean each visit is its own split pair; SWA layers need the same KV
care as full attention.

## 8. Report

`PLAN-microbatch-report.md` in the worktree: phase 0 table (h, h2, c, c2 per model and batch size, model prediction,
measured T(1)+T(1) vs T(2)), the gate decision, and if built: diff summary, correctness checks, A/B numbers, what to
keep. Update the memory file for this work.
