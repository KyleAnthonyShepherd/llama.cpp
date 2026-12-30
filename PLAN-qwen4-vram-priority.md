# PLAN - what deserves VRAM on Qwen4, and where the attention cache should live

Status: 2026-12-30. Section 9: long prompts without tensor cores. Steps 1 and 2 are built (branch `gen-step-buffers`, section 7), step 3 is built in our own form (branch `kv-host-rows`, section 8). Sections 1-6 are the review before that, written after `2dbf21f4c` / `1dbc1a127`.
Related: `PLAN-kv-host-streaming.md` (dense attention, Bonsai), `PLAN-moe-cache-merge.md`.

## 1. Inventory at ~81.7k cells, during generation

Laptop imitating the 1660 Ti: 450 MiB of the card hidden, row-list attention off, `-ub 4096 -ubg 512`, MTP. State after an 81k prompt with one image, build `1dbc1a127`. Sizes are from the log. "Read per step" is computed from the graph, not measured.

| What | MiB | Where | Read per generation step | Verdict |
|---|---|---|---|---|
| dense weights (attention, router, output, ...) | 2358 | VRAM | all of it | keep |
| attention K/V, 10 QSA layers, F16 | 1595 | **RAM** | attends to at most ~2304 of 81664 cells per token and layer (~45 MiB), but all 1595 MiB are copied | the selected rows are vital, the other 97 % are idle |
| indexer cache (raw and pooled keys) | 399 | VRAM | the pooled keys, ~50 MiB | pooled half of 1 row in 4 is hot, the rest is idle |
| hot experts, 14 slots of 74 | 1036 | VRAM | the experts that are picked | useful, but less than the K/V |
| compute buffers of target + draft, sized for 512 tokens | 637 | VRAM | a step has 1-4 tokens and needs ~120 (section 2) | **~520 idle** |
| draft K/V + indexer | 199 | VRAM | several times per step | keep |
| recurrent state | ~70 | VRAM | all of it | keep |
| CUDA scratch pools | ~58 each context | VRAM | peak use 40 | small |

Bytes per step over the bus when the K/V is in RAM: 1595 MiB, ~167 ms at 10 GB/s, of a ~250-275 ms step. The rows that attention really uses would be ~45 MiB, ~5 ms at 10 GB/s.

Measured speed (same simulation, single setup): K/V in VRAM 17-22 t/s at 77k; K/V in RAM 7-10 t/s at 81k, with 12-14 hot slots.

## 2. Compute buffers against `-ubg`

`-c 81664`, row-list attention off, target / draft, MiB:

| `-ubg` | 512 | 128 | 64 | 32 |
|---|---|---|---|---|
| | 407 / 257 | 231 / 197 | 60 / 61 | 56 / 56 |

**Do not simply set `-ubg 64`.** Tried on the 81k image request: both target caches then stay in VRAM, the prompt finds no room for a large ubatch and runs at 110-120 t/s instead of ~470. One size cannot serve both phases.

## 3. How well the policies work now

Order in which things leave: large ubatch buffers, hot slots, K/V cache (all layers), weights (GPU lease only). That order is right. The rest is not:

1. **Idle buffers are never candidates.** 640 MiB for 512-token batches stays through a generation. The K/V missed its place by ~100 MiB.
2. **A prompt and a generation want opposite things** and share one policy. A prompt wants the large ubatch (K/V may be in RAM: one copy serves thousands of tokens). A generation wants the K/V.
3. **Return checks the main K/V first, but if it misses, the indexer cache takes the room** (399 MiB), and then the hot slots (1036 MiB). After that the K/V cannot return. `kv_back_before_slots()` counts the slots as free, not the indexer cache, the compute buffers or the pools.
4. **All or nothing.** 5 MiB short means 1595 MiB in RAM. The reason given in `plan_placement()` (7 of 16 layers in RAM was 2x slower) was measured on another model with dense attention.
5. **The draft's K/V is not tried when the server is idle**, only at a generation step.
6. **The log misleads**: "KV cache moved out and back" is printed when any of the caches came back.

## 4. What others do

- **Upstream default: bad for this case.** The cache is F16 (`cache_type_k/v`), all on the device or, with `-nkvo`, all in RAM. With `-nkvo` Qwen4 copies the whole indexer cache for each token: 1.5 t/s at `-c 262144`, 11.4 with a CPU gather (issue #34479, PR #34481, closed without a merge).
- **Upstream `--kv-offload-dir` (#34174, merged 2026-12-21, after our last sync).** K/V of the sparse layers in RAM or on disk, only the picked rows go to the GPU; the indexer cache stays on the device. Covers qwen4exp. Decode 5.0 -> 7.0 ms per token on an RTX PRO 6000. Refused on Windows.
- **#35383 + #35384 (open).** The K/V in pinned RAM, the GPU gathers the rows itself, no staging buffer. Reports disagree: RTX 2070 Super 8 GB on PCIe 3.0 with experts on the CPU, 50k tokens: 28.6 t/s off, 26.1 file, 28.2 pinned, 660 MiB less VRAM. This is the closest machine to the home server. An RTX 5080 user got 228 -> 53 t/s with pinned; not explained yet.
- **#35869 (open).** A small LRU cache of picked rows in VRAM: 43-86 MiB, 7.46 -> 5.65 ms per token, 82-90 % hits.
- **HiSparse** ([arXiv 2608.07009](https://arxiv.org/abs/2608.07009), in SGLang): the same idea as an exact method: full history in RAM, small fixed GPU cache.
- **Twindex** ([2611.25078](https://arxiv.org/abs/2611.25078)) and **IndexerStage** ([2611.28625](https://arxiv.org/abs/2611.28625)): once the K/V is in RAM, the indexer cache is the next bottleneck. Twindex is not exact. Not needed at 80k.
- Methods for dense attention (HGCA, InfiniGen, ShadowKV) guess which cells matter. [2604.08426](https://arxiv.org/abs/2604.08426) finds clear quality loss on context-heavy extraction, which is the geocrawler's work. Qwen4 picks its cells itself, so nothing has to be guessed.

**Conclusion:** do not split Qwen4's cache by layer. Split it by row: all of it in RAM, the picked rows in VRAM. This makes most of section 3 moot for the K/V.

## 5. Plan

Each step stands alone. Stop when the goal is met: generation at 80k close to the speed with the K/V in VRAM, prompt speed unchanged.

**Step 1 - small buffers while generating.** At the first generation step size the compute buffers for what a step needs: active heads x (1 + draft tokens), rounded up, at least 32; back to the present sizes for a prompt. Hydra heads count when the request is launched. Frees ~520 MiB for the K/V or 7 hot slots.
Check: hot tier batches (up to 127 tokens) and short prompt tails must not flip the size at each turn; 1, 4 and 8 heads; images.

**Step 2 - return order.** Before the K/V is given up as too large: shrink the buffers (step 1), trim the pools, let the indexer cache make way. Log each cache by name. Try the draft's K/V when idle too.

**Step 3 - take #34174 in the next upstream sync**, then try #35383 / #35384 / #35869 on a branch. Open points for this fork:
- the feature picks rows through the row lists (`fused_kv_rows`). The 1660 Ti build looks like it runs without them (buffer sizes in Kyle's log fit that path). Check this first: `flash_attn ... kv rows` in the server's start log at `-lv 4`
- it must work with `--ctx-max` (resize and relayout), slot save and restore, hydra's unified cache, and MTP batches of 2-4 tokens
- Windows is refused upstream; the home server is Linux
- pinned RAM cannot be paged out: 1.6 GB at 80k, ~5 GB at 262k in F16, on a 32 GB box that already runs close to its limit
- wait for the explanation of the RTX 5080 slowdown

Expected from step 3: K/V traffic per step from ~1595 to ~45 MiB per token, and 1.6 GB of VRAM free for about 21 hot slots or a larger ubatch.


## 6. Not known

- The 1660 Ti was only simulated. Nothing in section 1 was measured on the home server.
- What a hot slot is worth against the same MiB of K/V was not measured one by one, only the totals above.
- Speeds are from few runs; drafts vary from run to run (8.5 and 10.1 t/s for one build and request).

## 7. Steps 1 and 2 as built

- **A size below `-ubg` only while a KV cache is in host memory.** `-ubg 512` stays the floor otherwise. Shrinking at every turn was tried: 7 more hot slots brought no speed, and the switches made short turns ~1 s longer (39 -> 29 t/s). The size is the generation step rounded up (at least 32), so it follows the active heads. `LLAMA_UBATCH_STEP=N` sets the smallest size, 0 turns it off.
- **The main KV cache comes back first**; the indexer cache makes way if that is enough. The draft's cache comes back too. Two failed tries per context size, then no more: before, a cache that nearly fitted was tried at every token (5 t/s).
- **A long prompt can move the caches out again** when the ubatch it gets is less than half of what it could use.
- **Hydra with an MTP draft on Qwen4 failed** ("failed to process speculative batch"), also before these changes: the draft had one state cell for all heads, and the buffers were still sized for the prompt when the heads began to share cells (1.4 GiB). Both fixed.

81k request with one image, simulated 1660 Ti: generation 7-10 -> 15-19 t/s, all 2 GB of KV back on the device; prompt 647-649 t/s, 469-501 before. Short turns unchanged.

Why `-b 8192 -ub 4096 -ubg 512` (sessions of 2026-10-25 and 10-27, Qwen3.6-35B): every ubatch uploads the experts once, so 4096 is the fastest prompt (230 t/s at 512, 630 at 2048, 860 at 4096, 320 at 8192, where the buffers overflow 6 GB). `-ub 512` had the best generation, so `-ubg` goes back to it. `-b 8192` lets `--mtmd-pack` take 8 pages at a time. No size below 512 was compared for the 35B then.

Open: not run on the home server. The k-pool reserve stays at 5 times the pools after the first hydra, which costs later long prompts VRAM.

## 8. Step 3 as built

**The GPU reads only the picked rows of a K/V cache in RAM.** Internal op `ggml_internal_kv_gather_rows` (`ggml-cuda/internal-ops-kv-gather.inc`, CPU version in `ggml-cpu/ops-kv-gather.inc`): a kernel reads the listed rows from pinned memory over the bus, plain flash attention runs over the compact result. One hook in the scheduler keeps it from copying the cache. It is on whenever the cache of a QSA layer is in RAM and the step is small; a prompt batch copies the window as before. `LLAMA_KV_GATHER=0` turns it off.

- One list serves up to 32 tokens, also of several hydra heads. With lists of 8 tokens the 4 heads read each row twice (14,815 rows per layer and step, 7,166 different ones).
- The attention kernel skips the empty end of a list (`mask_of_list` in `fattn-common.cuh`). Before, a single list was computed at its full length, about twice the rows in use.
- The kernel runs 32 blocks: 0.43 ms per read against 0.57 with one block per row.

**`--kv-cpu-layers 99` keeps the attention cache in RAM for good.** It no longer moves the indexer cache. The VRAM goes to hot slots.

**`LLAMA_KV_PINNED=0`: the same without pinning the cache.** The CPU copies the picked rows into the small pinned staging buffer that the scheduler has anyway, and only the rows in use are uploaded. Bit-identical to the pinned way. The CPU has to wait for the list of the GPU in each layer, that is the remaining cost. Also the fallback if the system refuses pinned memory.

Why not #34174 / #35384 themselves: the first refuses Windows and comes with the next sync, both lean on the row-list attention. That needs tensor core kernels, which a `GGML_CUDA_NO_MMA` build leaves out (until section 9): the open question of section 5 is answered, the 1660 Ti build runs without row lists ("Flash Attention over K/V rows not supported, set to disabled"). The gather does not need them.

77k cells, MTP, ms per step (tokens - accepted drafts), second of two replies. Simulated 1660 Ti = laptop, real NO_MMA build, 450 MiB hidden:

| | K/V in VRAM | RAM, full copy | RAM, picked rows, pinned | RAM, picked rows, not pinned |
|---|---|---|---|---|
| simulated 1660 Ti | 87-92 (0 slots) | 278 (17) | 65-68 (20) | 71-76 (20) |
| laptop card, MMA build | 84-100 (0) | | 68 (20) | 81 (20) |

- 4 hydra heads, 20k root, 80 tokens each, requests after the first: 11.0-11.7 s pinned, 11.8-12.1 s not pinned, 10.8-11.8 s in VRAM (without the requests under heat throttling, see below). Before the fixes: 10.4-11.4 s against 9.3 s.
- 4 hydra heads, 77k root: refused before ("not enough memory for the states of 4 heads"), now the K/V makes way.
- Prompt: RAM is not slower. Laptop card, 77k: 1010 t/s pinned against 771 in VRAM; the first 33k tokens 1026 pinned, 993 not pinned. Simulated card, first 25k: 542 against 533. The 11 % loss noted here before came from the simulation: it hid 450 MiB and also counted the 137 MiB that Windows had refused.
- Attention output against the full window, both computed in one graph, batches of 1 to 23 tokens: worst NMSE 1.2e-5. Two runs that both use the full window differ in the reply too (random words as prompt), so replies are no test.
- Heat: the laptop CPU falls to ~0.8 GHz for up to 20 s after a long prompt, then every mode takes 500-700 ms per step. Compare only requests after that.

### KV hot slots (row cache in VRAM, #35869): measured, not built

Rows picked at 77k by one reply: ~3,630 per layer and step of 77,568. 58 % were also picked in the step before. An LRU cache of 2x the rows of a step (~145 MiB) would hit 70 %, 4x 82 %. 4 hydra heads at 20k: 2x hits 95 %, but that is 290 MiB, most of the 20k cache. The reads are ~14 ms of a 70 ms step before the 32-block kernel, ~11 after it. So the cache saves 7-8 ms and costs 2 expert slots, ~1.5 ms each: about 5-7 % net. Worth more without pinned memory or on a slower bus.

### Why reading pinned memory pays here and did not before

| Earlier try | Result | Difference |
|---|---|---|
| 2026-09-19, attention kernel reads the host KV itself (`PLAN-kv-host-streaming.md` B3, dense attention) | 918 ms per token against 112 for a copy from pinned memory | the kernel read each row 6 times over the bus, and dense attention needs every row. Here a small kernel reads each picked row once |
| 2026-10, pinned experts for prompts (`PLAN-image-prefill.md`) | no gain | the same bytes cross the bus either way |
| 2026-11-24, `-lm none` for the expert fetch lane | ~4 % over mmap with an upload thread, +15-18 GB of commit | pins all weights. Here 1.6 GB at 80k cells |
| 2026-11-25, GPU reads part of the cold experts | not built, 1-2 ms at best | the CPU can compute with experts where they are, both share ~40 GB/s of RAM. Attention on K/V in RAM had no such cheap way |

Pinning is not the main point: `LLAMA_KV_PINNED=0` keeps most of the gain. The gain comes from reading ~5 % of the rows instead of all, and from the ~20 hot slots that fit in the free VRAM.

## 9. Long prompts without tensor cores

**Cause.** Upstream allows row lists (`kv_rows`) without a bias only in the MMA and vec kernels. A NO_MMA build fell back to a mask over all cells, so each prompt batch scanned the whole cache.

**Fix.** The tile kernel had the code for row lists, compiled only together with an indexed bias. It is now also compiled for the shape of Qwen4 (and Qwen3.5 MoE): 256 values per head, 8 query heads per K/V head, F16 K/V. `ggml_cuda_flash_attn_ext_tile_has_kv_rows()` in `fattn-tile.cu`, one branch in `fattn.cu`. Quantized K/V stay on the old path. `LLAMA_KV_ROWS_DISABLE=1` turns row lists off.

Simulated 1660 Ti, K/V in VRAM:

| | before | after |
|---|---|---|
| 12k tokens on top of 77k, laptop cool | 192 t/s (63 s) | 568 t/s (21 s) |
| the same with `--kv-cpu-layers 99` | | 597 t/s |
| whole 77k prompt | 334 t/s | 502 t/s, with heat throttling from ~41k on |
| reply at 77k, ms per step | 109-114 | 109-117 (hot laptop, both) |
| 4 hydra heads, 20k root, not simulated | 11.9 s | 10.0 s |

Row lists against the full mask in one graph, batches of 1 to 1024 tokens: worst NMSE 7e-6. `test-backend-ops -o FLASH_ATTN_EXT`: 4734 of 4734 (NO_MMA, 12 cases new), 4959 of 4959 (normal build). The changed files compile with nvcc for sm_75.

### Open

- The home server itself: PCIe 3.0, Linux, and its RAM. The cache is 1.6 GB at 80k cells and ~5 GB at 262k, and a growth holds two copies for a moment.

## 10. RAM all the time, or a hand-off? (2026-12-30)

Hand-off. ms per step after the first reply, MTP on, one chat state per size loaded in both modes, 256-token replies, rows with a throttled CPU (< 90 % of base clock) left out. Hot slots in brackets:

| tokens in the chat | sim. 1660 Ti, VRAM | sim. 1660 Ti, RAM | laptop card, VRAM | laptop card, RAM |
|---|---|---|---|---|
| 4k | 61 (23) | 67 (25) | | |
| 16k | 65 (18) | 73 (24) | 59 (18) | 64 (24) |
| 32k | 67 (12) | 71 (22) | | |
| 48k | 71 (6-7) | 72 (21) | 68 (6) | 67 (21) |
| 64k | 94 (1) | 80 (20) | 85 (0) | 70 (20) |
| 100k | 181 (0) | 86 (15) | 134 (0-1) | 77 (15) |

- Reading the rows from RAM costs ~5-7 ms per step at any size. In a short chat the cache is small, so RAM buys only 2-6 slots: not enough.
- The last ~6 slots are worth the most. The lines cross where about 6 slots are left (~48k here). The point is a number of slots, not of tokens: it moves with the free VRAM.
- 100k in VRAM mode is the worst case of the old rule: `kv_back_before_slots()` gives up all 13 slots and 2 of 10 layers still do not fit. The rule is from the time when a cache in RAM was copied whole at each step.
- Superseded by the K/V slots (`PLAN-qwen4-kv-hot-slots.md`), which need no hand-off. Proposed rule (not built): when the K/V would leave fewer than ~7 slots and the rows can be gathered, move all of it to RAM and keep it there; `kv_back_before_slots()` leaves it alone. Back to VRAM when a new chat shrinks the context.
- Found on the way: the refused 100k prompt, fixed in section 11.

## 11. What still takes hot slots when the K/V is in RAM, and the refused 100k prompt (2026-12-30)

The drop from 20 to 15 slots between 64k and 100k was mostly waste. With `--kv-cpu-layers` the compute buffers stayed at `-ubg 512` while generating: that size copies the whole window of a layer (200 MiB at 100k), a step of up to 32 tokens reads only the listed rows. The switch to small buffers looked only at a cache that was pushed out of VRAM. Now `kv_out()` counts a cache that is in RAM for good too:

| tokens | slots before | slots now | ms per step before | now |
|---|---|---|---|---|
| 16k | 24 | 27 (the count at load) | 62.6 | 59.9 |
| 64k | 20 | 23 | 69.5 | 67.8 |
| 100k | 15 | 20 | 77.5 | 71.4 |

(simulated 1660 Ti, two runs each in the order old, new, new, old, turns after the first, laptop cool; so not to be compared with the table of section 10)

- Down to the step size only after a large prompt or after 192 steps at 512. Every switch of target and draft re-uploads the slots: done at each turn, a 300-token message took 7.4 s instead of 6.4 s.
- What still grows on the device, by design: the index that picks the rows, 5.0 KiB per token for the target and 0.5 for the draft, 541 MiB = 7 slots at 100k. That explains the 3 slots between 64k and 100k. All else is constant.
- Built, section 12: a step reads 1/8 of that index, the pooled half of one row in 4 (`hparams_idx.indexer_kpool_row`). A dense pooled table on the device (~68 MiB at 100k) and the raw keys in RAM would free ~470 MiB = 6 slots at 100k. It changes upstream's cache layout, also for saved states.
- With 5 slots more, the hand-off of section 10 should come a bit earlier than 48k. Not measured.

**The refused prompt.** Two large prompts in a row with one token of reply between them: the growth starts with the 4096 ubatch, its buffers (1.6 GB at 100k cells) do not fit, and `set_n_ctx()` rolled back, "exceeds the available context size". In both cache modes, and the code on master is the same. Now it halves the ubatch down to `-ubg` before it gives up. Check: 16k prompt, then 100k at once: old build refuses in both modes, new build goes to 2048 and answers with a code planted at the start.

## 12. The index: only what each step scores stays on the device (2026-12-30)

One pooled key per 4 cells is now in a dense table on the device, the cache rows hold the raw keys only. The raw keys follow `--kv-cpu-layers` into RAM; the GPU reads those of the few blocks that an ubatch completes. Code: `src/llama-memory-hybrid-idx-table.inc`, hooks in `llama-memory-hybrid-idx.*` and `qwen4exp.cpp`. Only for `indexer_kpool_row = 1` (qwen4exp), glm5-next is as before.

Index of target + draft on the device at 100k tokens: 541 MiB before, 68 MiB with the K/V in RAM, 338 MiB with it in VRAM.

| tokens | K/V in RAM: slots, ms per step | before | K/V in VRAM: slots, ms per step | before |
|---|---|---|---|---|
| 48k | 27, 69 | 25, 69 | 7, 66 | 6, 67 |
| 64k | 27, 66 | 23, 67 | 2, 74 | 0, 83 |
| 100k | 27, 69 | 20, 71 | 0, 87 | 0, 165 |

(simulated 1660 Ti, turns after the first; RAM: two runs each in the order new, old, old, new; VRAM: one run each. 27 slots is the count at load, the store never grows past it)

- In RAM the last slots bring little speed (2-3 %). In VRAM mode the K/V now fits at 100k, before 2 of 10 layers stayed outside.
- The line between VRAM and RAM is still near 48k-55k.
- After a restore or a resize all pooled keys are stale. More than 256 of them are made again by a small graph of their own in a memory update, 4096 at a time (16k keys: 0.1-0.2 s the first time), not inside the graph of the batch, whose reserve had to have room for all of them.
- A new hydra head reads the slots of its root, nothing is made again. Slots of dropped blocks are collected when the free ones run out. Sequences that share cells in different groupings can need more slots: then the table gets one per cell.
- Saved states are 7 % smaller. States from before still load (the pooled half of each row is skipped, the compatibility id is the same). An older build refuses a new file: "mismatched key row size".

Checks: top-5 log-probabilities bit-identical to the old index (64k, K/V in RAM, 160 tokens, state saved by the old build; 16k, VRAM, no draft, 200 tokens). In VRAM at 64k with the draft the reply differs from token 26 on: the draft's K/V now stays on the device, which it did not before. 157 models on the CPU, qwen4exp on the GPU with the new paths forced (both builds, pinned and not), hydra, 100k with a planted code, Linux build with fatal warnings.

Found, older than this: `test-llama-context --test reserve` with `GGML_SCHED_DEBUG_REALLOC=1` aborts on the MMA build (row lists, 256 cells, 2 sequences). Two runs of `test-llama-context` in one folder disturb each other (a fixed temp file name). With `-ehs 0` a 16k prompt on a full card can abort with out of memory, no slots can make way for the scratch.
