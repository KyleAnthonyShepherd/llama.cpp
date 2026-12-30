# PLAN - what deserves VRAM on Qwen4, and where the attention cache should live

Status: 2026-12-29. Steps 1 and 2 are built (branch `gen-step-buffers`, section 7), step 3 is open. Sections 1-6 are the review before that, written after `2dbf21f4c` / `1dbc1a127`.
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
