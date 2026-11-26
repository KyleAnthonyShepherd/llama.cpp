# PLAN-open-threads thread 1 report: fetch lane without the hot store tax, prompt-only, one switch (2026-11-25)

Worktree `I:\Kyle_Shepherd\opt-llama\.claude\worktrees\modest-spence-735719`, branch `fetch-staging` (from `inkling2-mini` f74c7a68b), uncommitted. Tools: `toolbag/tests/fetch_staging/` (`build.sh`, `ppl_lane.sh`, `sweep.sh`, `ab_prompt.sh` + `ab_sum.py`, `splits.sh` / `splits.py`, `req_s130/s250/s440.json`; logs in `out/`).

## 1. What the lane does now

Files: `src/llama-expert-tier.*`, `src/llama-expert-hotstore.*`, `src/llama-context.cpp` (three hooks), `src/llama-graph.cpp` (graph order, section 4), `common/arg.cpp` + `common.*` + `include/llama.h` (the flag).

1. **No staging VRAM (design A).** The plan op picks the cold experts to upload with the cost model (most rows first), then asks the hot store for slots (`llama_expert_hotstore::admit`). The worker uploads into those hot slots; the fetch part reads `dst_hot` there. Victims, in order: empty slots and the visit's layer's residents this visit does not pick; then (pooled store) the group's other layers' slots, least heat first; then the visit's busy residents, fewest rows first. Slots or experts that a background resync is still copying stay out.
2. **Safety.** The visit's hot part is built before the plan op, so it is queued on the compute stream before the plan op records `ev_free`; the worker waits for `ev_free` before it writes a victim slot. The cold op gets the cold mask as it was before the admission. The host masks change in the plan op; the device LUT rows of every changed layer are queued on the compute stream in the wait op (`admit_flush`), so later visits of looped layers see them in stream order. `ggml_backend_sched` runs splits in node order and `graph_optimize` reorders only inside a split.
3. **Prompt only (Kyle's request).** The lane runs only on batches of 16+ tokens, but its admissions used to stay in the store and cost decode 7-22% right after a prompt. Now the first admission of a prompt saves the slot owners, and at the second small batch in a row (the server sends a prompt's last tokens as a small batch of their own) `admit_restore()` puts every changed slot back. The put-back runs on the resync swap thread, now on a stream of its own with chunked async copies (one blocking copy per slice reached only ~3 GB/s), hottest experts first, and the slots turn hot chunk by chunk as they land (`poll_swaps` publishes progress). A prompt that comes while a put-back is still in flight waits for it, so it does not run on a cold store. Measured put-back: 1.4 GB mean on Qwen, 110-530 ms (median ~290).
4. **One switch.** `--expert-fetch off|auto|N` (`LLAMA_ARG_EXPERT_FETCH`), default off. auto = up to 64 uploads per visit (the free slots and the cost model limit it); N = at most N.
5. **Measured rates and a per-model limit.** Bulk upload rate: a 3-pass probe at load and the hot store plant (floored by the lane rate). Lane upload rate and cold row cost: fitted online (EWMA) from the worker's timed uploads and the cold part's time. An efficiency factor (measured visit time / modeled) scales the model. From these, `fetch_limit_calc` gives the largest batch where the lane beats the full upload (uniform picks over the cold experts, the best CPU / link split, against all experts at the bulk rate); a grown ubatch above the split size takes the lane only up to it. Measured at the end of the Inkling server run: 312 tokens; Qwen stays at 512.
6. **Env knobs.** Removed: `LLAMA_EXPERT_FETCH` (use the flag), `_MIN_TOKENS`, `_TIER`, `_WORKER`, `_PCIE_GBS`, `_CPU_GBS`, `_ROW_US_MB`. Left: `LLAMA_EXPERT_FETCH_RATES=<upload GB/s>,<row us/MB>[,<bulk GB/s>]` (the one debug override: fixed rates, so repeat runs are identical), PROBEs `LLAMA_EXPERT_FETCH_TRACE` and `LLAMA_EXPERT_FETCH_AB_FILE` (in-process A/B: graphs built while the file exists have no lane and no tier above the split).
7. **Bug fixed on the way.** The MTP draft context set the global fetch switch to off, so in the server the lane died at the first hot store resize. Only contexts with a hot store set it now.

## 2. Server A/B, lane on vs off in one process (the done bar)

`ab_prompt.sh` with Kyle's flags + `--expert-fetch auto`, rounds off / on / on / off x3 (6 requests per arm): before each measured prompt a primer of another size, then the prompt (`cache_prompt` false) with 200 greedy tokens after it; then `req_code06` (44-50-token prompt, 500 tokens). Summaries by `ab_sum.py`.

Qwen 3.6 35B (v4 = final code):

| Qwen request | prompt off -> on | decode right after, off -> on |
|---|---|---|
| 132 tokens | 1673 -> 874 ms (1.91x) | 39.87 -> 37.84 t/s (-5.1%) |
| 244 tokens | 1801 -> 1390 ms (1.30x) | 41.48 -> 41.69 (+0.5%) |
| 434 tokens | 1990 -> 1977 ms (1.01x) | 37.30 -> 39.26 (+5.2%) |
| 44 tokens, 500 decoded | 512 -> 403 ms (1.27x) | 41.57 -> 40.73 (-2.0%) |

Decode is within run noise (mean -0.4%; single requests swing +-5-9% on this laptop). Before the put-back the same A/B gave decode -7..-22% right after the prompt (e.g. 434 tokens: 42.1 -> 32.9 t/s in the first round).

Inkling 2 Mini (v4):

| Inkling request | prompt off -> on | decode right after, off -> on |
|---|---|---|
| 143 tokens | 4283 -> 3406 ms (1.26x) | 17.20 -> 16.80 t/s (-2.3%) |
| 269 tokens | 4254 -> 4175 ms (1.02x) | 17.48 -> 17.11 (-2.1%) |
| 485 tokens (above the lane limit: full upload in both arms) | 4261 -> 4285 ms (0.99x) | 16.25 -> 16.21 (-0.2%) |
| 50 tokens, 500 decoded | 1788 -> 1539 ms (1.16x) | 20.11 -> 19.62 (-2.4%) |

- Decode within run noise (mean -1.7%; single requests swing +-3-5%). The old N=48 lane cost Inkling 13% decode for its staging VRAM.
- With `-ubg 32`, a prompt above 127 tokens grows the ubatch, and the hot store is resized and re-planted from the heat at that switch and the next one, in both arms. So after the 143 / 269 / 485-token prompts nothing is left to put back; only the 50-token request needs a put-back (300-600 slots, 1.4-2.7 GB, 220-350 ms).
- The ubatch switch (~0.6 s for the store resize, section 11 of PLAN-inkling2-mini.md) is in both arms' prompt time and caps the gain above 127 tokens; the lane limit settled at 360 tokens (efficiency 1.07x).

## 3. Perplexity pass time (s per 512-token pass, `ppl_lane.sh`)

`-c 512 -b 512 --chunks 4 -t 8 -ehs -1 --expert-sync -1 -epf 0 --expert-tier-max-tokens 512`. Separate processes, so +-20% between runs; "old lane" = staging N=48 (PLAN-fetch-lane.md 6.3, other day). These runs are before the put-back (perplexity sends no small batches, so it does not change them).

| ubatch | Qwen full | Qwen tier | Qwen lane | Qwen old lane | Inkling full | Inkling tier | Inkling lane | Inkling old lane |
|---|---|---|---|---|---|---|---|---|
| 128 | 7.08 | 4.97 | 1.84 | 2.26-2.32 | 12.67 | 15.80 | 4.45 | 5.40-5.48 |
| 256 | 3.36 | 4.62 | 1.52 | 1.68-1.70 | 6.45 | 15.15 | 3.68 | 4.02-4.12 |
| 512 | 1.89 | 4.46 | 1.41 | 1.45 | 3.85 | 14.89 | 3.49 | 3.24-3.33 |

- Victim rules tried: "rows" (a fetched expert takes only a resident with fewer rows) fetches ~15 per visit at 512 tokens (Qwen 1.80 s, Inkling 6.32); own-layer "any" fixed Qwen (1.41) but not Inkling (5.55 at 512), because the pool gives Inkling's NVFP4 layers ~30 slots and the q8_0 layers ~7; cross-layer victims in the pool fixed that (3.49). With the put-back the order only has to suit the prompt, so the fastest rule is the code path.
- Repeat runs with fixed rates give identical chunk values at every size on both models (e.g. Qwen 512: 4.0407 5.4562 4.2934 3.6124 twice; Inkling 128: 4.4921 3.2482 2.8051 2.4688 twice), including the looped-layer LUT updates. With fitted rates a run's plans depend on timing, so values move in the last digits, like any change of which device computes an expert.
- Lane off allocates 37 Qwen slots again (the N=48 staging took 2).

## 4. Split count (3.3), exactness

- **Split count** (`splits.sh`, one perplexity chunk at ub 64, `GGML_SCHED_DEBUG=2 -v`, splits of the graphs that hold lane ops). First version: Inkling lane graphs had **200 splits against 104** without the lane; `ffn_moe_fetch_ids` formed a CPU split of its own at 48 visits, between two GPU splits. Cause: graph order, not the scheduler. The wait op was first reached through the final `add(hot + cold, fetch)`, so it came after the GPU `add(hot, cold)`. Fix in `build_moe_ffn` (`src/llama-graph.cpp`, 2 expands): the hot part is expanded before the plan op and the wait op right after the cold part. After it: **Inkling 104 / 104, Qwen 88 / 86** (lane on / off), no split made of fetch ops only. Nothing to hand to thread 2. The expand of the hot part also makes the slot-safety order (hot part before the plan op) explicit instead of depending on DFS order.
- **Repeat runs** (fixed rates, ub 128, after the reorder): Qwen 4.0005 5.4464 4.2764 3.6152 twice, Inkling 4.4921 3.2482 2.8051 2.4688 twice, the same values as before the reorder.
- **KLD vs stock** (`-ehs 0 -ub 32` base, 4 chunks): Qwen ub 128 tier 0.01471 +- 0.0020, lane 0.01477 +- 0.0020 (same top p 96.6 / 97.1%); Inkling ub 128 tier 0.00380 +- 0.0005, lane 0.00355 +- 0.0003 (98.9 / 98.7%). In band.
- Pass time after the reorder (separate processes): Inkling ub 128 4.45-4.68 s, ub 256 3.95 s (before: 4.45, 3.68).

Open: the Inkling lane limit (360-512 from the model) is above the server's real crossover (~270 tokens, even there); the ubatch switch at 127 tokens dominates Inkling's prompts above it.

## 5. Kyle's command lines

Both: the usual flags plus `--expert-fetch auto`, nothing else (mmap weights, no `-lm none`, no env vars).

- Qwen 3.6 35B: prompts of 44-250 tokens 1.3-1.9x faster, ~even at 434 (lane limit 512 by the model); decode unchanged within noise; MTP verify and hydra steps (< 16 tokens) never take the lane.
- Inkling 2 Mini: prompts up to ~150 tokens 1.16-1.26x faster, even at 269-485; decode unchanged within noise.

The code default stays `off` until Kyle decides; with the put-back the plan's condition for `auto` as the default (no decode tax) is met.
