# Plan: K/V hot slots for Qwen4

Written 2026-12-30. Status: phases 0 to 5 built the same day, results in section 8. Builds on branch `kv-host-rows` (worktree `opt-llama-draftoom`), see `PLAN-qwen4-vram-priority.md` sections 8-11.

## 1. The idea

Today's proposal is a hand-off: the whole K/V cache is in VRAM until about 6 expert slots are left (~48k tokens), then all of it moves to RAM and the expert slots jump to ~20.

Kyle's idea: expert slots lose value as more are added, so give a few of them to the K/V rows that are read again and again.

The numbers support it, and they go one step further: **with K/V slots the hand-off is not needed at all.** The full cache is always in RAM. A small fixed part of VRAM (80-160 MiB) keeps copies of the rows in use. A chat up to 4k-8k tokens fits into it completely, so a short chat has no transfers, and a long one only reads what changed.

One slot holds K and V of the same row. The attention always needs both, so a K slot without its V slot would save half a read and never a whole one.

## 2. What a slot is worth

Both sides in ms saved per 74 MiB of VRAM (one expert slot = one expert in each of 40 layers).

**Expert slots.** Replay of recorded router picks of Qwen3.6-35B, 2 tokens per step, decay 0.995, 36 GB/s of RAM. Same expert count and same 8 picks as Qwen4, but not Qwen4:

| expert slots | picks that hit | ms saved per extra slot |
|---|---|---|
| 0 -> 2 | 8 % | 0.93 |
| 4 -> 7 | 21 % | 0.54 |
| 10 -> 14 | 32 % | 0.38 |
| 18 -> 22 | 41 % | 0.29 |
| 26 -> 30 | 48 % | 0.24 |

Measured live on Qwen4 with MTP (steps of up to 4 tokens, so each slot saves more): 1.2 ms per slot from 15 to 20 slots at 100k, 0.6 ms from 20 to 23 at 64k. So the fall is real, but a slot around number 20 is still worth 0.6-1.2 ms.

**K/V slots.** Replay of the rows Qwen4 picked at 77k with MTP, 105 steps, ~3,600 rows per layer and step = 70 MiB per step, 6.2 ms at 12 GB/s:

| K/V slots | rows per layer | rows that hit | ms saved per extra 74 MiB |
|---|---|---|---|
| 0.5 (37 MiB) | 1,900 | 28-40 % | 4.9 |
| 1 (74 MiB) | 3,800 | 56-58 % | 2.3 |
| 2 (148 MiB) | 7,600 | 72-73 % | 0.9 |
| 3 (222 MiB) | 11,400 | 79 % | 0.4 |
| 4 (296 MiB) | 15,200 | 82-83 % | 0.2 |

So the best size is **1 to 2 slots**, and more than 2 is a loss. Expected at long chats: 4.5 ms less reading, 1-2.5 ms lost for 2 expert slots, a little for the lookup: **2-3 ms of ~70, about 3-5 %** over "K/V in RAM". More where reading is slower: not pinned (81 against 68 ms on the laptop card), or a narrower bus.

Weak points of these numbers:

- The K/V recording is a reply to a prompt of random words. Upstream has real text (code, one token per step): 90 % hits at 32k and 82 % at 128k with 8,192 rows per layer. Ours gives 73 % for that size, so real use is probably better than the table.
- One recording, 105 steps.
- The replay of the experts and the live measurement differ by a factor of 2-3. Only the live one counts for the bank size (phase 0).

## 3. Upstream has most of it

llama.cpp PR #35869 (open draft, 269 lines, stacked on #35384): `LLAMA_KV_OFFLOAD_ROWS=4096|8192`. RTX PRO 6000: 7.46 -> 5.65 ms per token with 86 MiB. Output byte-identical.

How it works, all on the GPU inside the graph, no wait for the CPU:

- Each layer has a bank (rows of K and V) and a tag table. Row number modulo the number of sets gives the set, 32 rows per set, least recently used goes out.
- A plan kernel marks each listed row as hit, miss to store, or miss to pass through. One warp per set, so there are no races.
- A gather kernel copies hits from the bank and misses from pinned RAM, and stores the misses on the way. Filling the bank costs no extra bus traffic.

On our recording this layout hits as often as a perfect LRU (58.5 against 58.6 % at 4,096 rows, 72.8 against 73.1 % at 8,192). So take the design, do not invent another one.

What does not fit us:

| Upstream | Here |
|---|---|
| only steps of 1 token | MTP steps of 1-4 tokens, hydra up to 32, one list for all |
| at most 8,192 listed rows | up to 9,216 with MTP, more with hydra |
| **a rewritten cell empties the whole bank** | a rejected draft is removed and its cells are written again by the next step: the bank would be emptied at almost every step |
| bank allocated with the cache, for good | `--ctx-max`, VRAM lending, GPU lease |
| pinned memory only | `LLAMA_KV_PINNED=0` is also wanted |

## 4. Design

**4.1 One op for K and V.** `ggml_internal_kv_gather_slots` in `internal-ops-kv-gather.inc`, next to the present one, own name so that the next sync does not collide. Sources: K, V, row list, bank, tags, epoch, written cells. Result: K rows and V rows, `ne[3] = 2`. The CPU version ignores bank and tags and copies from RAM: that is also the reference for the tests.

**4.2 Written cells, not a new epoch.** The plan kernel first drops the tags of the cells that this step writes (`k_idxs` of the ubatch, at most 32), then looks up the list. The new rows are in RAM by then, `cpy_k` / `cpy_v` come first in the graph. The rest of the bank stays valid through any number of rejected drafts.

**4.3 The epoch is for everything else.** It goes up, and with it the whole bank is empty, when row contents or cell numbers change outside such a step:

- clear, state restore (slot files, `--cache-ram`, hydra roots), K-shift
- resize, compaction, relayout, any move between RAM and VRAM
- a prompt batch or any graph without this op that writes cells which held rows before
- the bank itself was freed and allocated again

`seq_rm` alone needs nothing: a removed cell is not picked until it is written again. `seq_cp` in the unified cache copies no rows.

**4.4 Sizes.** 4,096 rows per layer = 80 MiB, 8,192 = 160 MiB. Default 8,192, 4,096 if fewer than ~6 expert slots would be left. The MTP draft has one K/V layer and reads ~12 MiB per step in two calls, half of it repeated: a bank of 8 MiB (4,096 rows) for it is the best value of all.

**4.5 Always RAM.** With K/V slots on, a Qwen4 cache starts in RAM and stays there. `kv_back_before_slots()` must leave it alone. The hand-off is dropped. No row is lost with the bank: RAM is always complete, so freeing the bank needs no copy back.

**4.6 VRAM lending.** Before a large prompt the bank is freed with the hot slots, the large ubatch needs the room. At the first generation step it is allocated before the expert store is refitted. It fills itself in ~5 steps out of rows that are read anyway, where an expert slot costs 74 MiB of upload.

**4.7 Switch.** `LLAMA_KV_SLOTS=N` rows per layer, 0 = off, for the tests. A flag only if Kyle wants one.

## 5. Steps

**Before the start:** the index work in `opt-llama-draftoom` touches the same files (`qwen4exp.cpp`, `llama-kv-cache*`, `llama-memory-hybrid-idx*`, `llama-context-memory-fit.inc`). It has to be finished and committed first. It also frees ~6 slots at 100k, so it moves the balance a little.

**Phase 0 - measure, no new feature.** Sets the default bank size of 4.4 and gives the numbers to compare with in phase 5. The build goes on in any case.

1. Record the picked rows on real text with MTP at 16k, 48k and 100k (temporary dump in the CPU gather, as for `d77.rows`), and one hydra run with 4 heads. Replay with `toolbag/tests/qwen4/kv_slots/kv_slots_sim.py`.
2. Live value of an expert slot on Qwen4: K/V in RAM, `-ehs` 10, 14, 18, 22 at 48k, alternating, laptop cool.
3. Default bank size = where the next 74 MiB of K/V rows save less than the expert slot they cost.

**Phase 1 - the op.** Port plan and gather kernel, with the written cells and lists up to 32 x 2,304 rows. A list with more rows than the bank passes the rest through, it never replaces a row of the same step. Compile for sm_75 too.

Test in `test-backend-ops`: error must be exactly 0. Cold, warm, written cells, overfull set, duplicates, padding, new epoch.

**Phase 2 - bank and tags in the K/V cache.** Own buffer, separate from the cache tensors so that it can be freed alone. All epoch cases of 4.3 in one place each.

**Phase 3 - graph and scheduler.** `build_attn_qsa()` uses the op when the cache is in RAM and the bank is there. The scheduler must read two sources in place (K and V, now only source 0), and `ggml_backend_sched_kv_gather()` must know a view of half the result. Rows that are read for longer than one step must not change the graph shape, or the graph is planned anew each time.

**Phase 4 - VRAM.** 4.4 to 4.6: allocation before the store refit, freed for large prompts, image encodes and the GPU lease, sizes counted by the fit at load.

**Phase 5 - checks.**

- Exact: same graph with and without the bank, difference 0 over 200 steps with MTP, with rejected drafts. Greedy text with `-ehs 0` identical.
- After each event of 4.3: planted-code question, and the exact check again. Most important: slot restore, `--ctx-max` growth, new chat after a long one, hydra.
- Speed at 4k, 16k, 48k, 100k: K/V in VRAM, RAM, RAM + 80 MiB, RAM + 160 MiB. Saved states, pauses, throttled replies left out (`turns.py`).
- Log per request: hit rate, MiB read. Then a wrong guess in 4.4 shows up in normal use.

**Phase 6 - later, only if needed.**

- Not pinned: the CPU copies only the misses. It waits for the list of the GPU in each layer already, now for the plan instead. Likely the larger gain (81 -> ~72 ms), and the better fallback for a machine short of RAM.
- A size that adapts by hit rate. The K/V curve is so steep before 1 slot and so flat after 2 that a fixed size loses little, so not first.

## 6. Risks

- **A stale row is silent.** Wrong attention input gives fluent text (seen with the first row-list kernel). So the exact test comes before any speed test, and RAM stays the only truth.
- **Small gain.** 3-5 % at long chats. The simpler reason to build it: one rule for all chat sizes instead of two modes and a switch point that depends on free VRAM.
- **Upstream may merge its version.** Then keep only 4.2, MTP and the VRAM lending as fork code.
- **RAM.** Always-RAM pins 20 KiB per token also for short chats: 0.3 GB at 16k, 1.9 GB at 100k. The home server has 32 GB and runs from disk when llama-server holds too much.

## 7. Order

The hand-off is not built, the K/V slots replace it. Phase 0 to 5 in order, after the index work is committed.

## 8. Results (2026-12-30)

ms per step, MTP, turns after the first, laptop cool, two runs each in the order slots, RAM, VRAM, 4096 and back. Simulated 1660 Ti = laptop, NO_MMA build, 450 MiB hidden:

| tokens | K/V in VRAM | RAM, no slots | RAM, 4,096 rows | **RAM, 8,192 rows (default)** | rows found in VRAM | expert slots VRAM / default |
|---|---|---|---|---|---|---|
| 4k | 53.9 | 61.0 | 58.4 | 58.4 | 98 % | 23 / 29 |
| 16k | 56.0 | 59.2 | 58.1 | 56.8 | 92 % | 19 / 29 |
| 48k | 66.1 | 63.9 | 61.1 | **60.6** | 82 % | 8 / 27 |
| 100k | 88.5 | 69.7 | 66.5 | **67.0** | 72 % | 0 / 24 |

- 3-5 % over RAM without slots at each size, as expected in section 2. One mode is enough: the hand-off is not needed. At 4k the average has the one switch of the compute buffers in it (~1 s per chat), the turn after it takes 53-55 ms in both modes.
- The laptop's own card (MMA build, one run each): 4k 57 against 52, 48k 59 against 65, 100k 65 against 88.
- 32k tokens of prompt on top of 16k: 658-685 t/s, 457-466 with the K/V in VRAM. Four hydra heads on 16k: 7.5-9.2 s against 7.6-8.5 s.
- **Cost:** a message of ~300 tokens in a 48k chat takes ~0.6 s more per turn than with the K/V in VRAM (it was so without slots too): such a batch still copies the window of each layer.
- RAM: the cache is pinned from the start, 20 KiB per token, 1.9 GB at 100k. Before, only a cache that did not fit was in RAM.

What is different from the plan:

- 4.2 and 4.3: the cache notes each cell that decode writes and sends up to 64 of them with the next graph that has the op, also if other graphs ran in between. More than that, and everything else that writes rows, starts a new epoch.
- 4.6: missing slots count as "spilled" bytes of the cache. The code that brings a cache back before the hot store then also brings the slots back, and a prompt that lacks room, an image or a lease frees them. No new rules.
- 4.7: on by itself for Qwen4 with experts in host memory, pinned memory, one stream, F16 or F32, flash attention, and a device that has the op. `LLAMA_KV_SLOTS=N` rows per layer, 0 = as before.
- Not in the plan: with `-ehs -1` the expert store may take more slots than were fitted at load. The fit counts the compute buffers of `-ubg`, a generation step needs ~200 MiB less. 24 -> 29 slots in a new chat.

Phase 0, real text (documentation, MTP): 82.7 % hits at 48k and 76.9 % at 100k with 8,192 rows, 66.5 and 61.4 % with 4,096. Hydra, 4 heads at 16k: 88 % with 7,600 rows.

Checks:

- `test-backend-ops -o ggml_internal_kv_gather_slots`: four steps over one bank, error exactly 0, 12/12 on both builds. With the drop of written cells taken out 0/12.
- A build that also reads each row from RAM and compares the bytes: no difference in 6,000 layer steps through new prompts, edits, short chats after long ones, restores, hydra, growth to 100k, plus an image and a GPU lease. With the notes and the reset at a restore taken out: 3,663 of 4,000 bad, and the replies were still fluent, about the wrong subject.
- 157 models on the CPU; qwen4exp on the GPU with the slots forced, banks of 32, 64 and 8,192 rows; Linux with fatal warnings, nvcc for sm_75.

The home server has not run it. Phase 6 is open.

## 9. Short chats were slower than before (2026-12-30)

Kyle saw fewer t/s in short chats without tools than with master. "what is an angora rabbit", new chats, laptop's own card: 51.6 ms per step on c3df219a9 against 55.5, although the new build had 6 expert slots more. Three causes:

- **The CPU stored the new rows.** `set_rows` into host memory runs on the CPU, so the GPU stopped in each attention layer. Now the op `ggml_internal_kv_store_rows` lets the GPU write K, V and the raw indexer keys into pinned memory itself, in graphs that read the cache in place. ~1 ms per step.
- **The buffers changed size in the middle of the first reply.** `llama_ubatch_settle()` does that at the end of the load.
- **The hot store took the driver's figure for free VRAM,** on Windows a budget of 5,130 of 6,144 MiB. It now takes the card's own, as the KV code does, and keeps `-fitt` free. Windows refuses the last ~280 MiB of the card: that is measured once at load (`llama_dev_probe_vram()`) and does not count as free, so all of `-fitt` can be allocated. With only what one refused buffer had told (~185 MiB) the first request aborted, a 4 MiB cuBLAS workspace had no room.

| laptop's own card | before | now |
|---|---|---|
| new chat, expert slots | 24 (master), 29-30 | 34 |
| first question after a start, ms per step | 53.1 (master) | 50-51 |
| later new chats | 51.6 (master) | 47-48 |

Same chats as in section 8, laptop's own card, `LLAMA_KV_SLOTS=0` (one run) against slots (two runs): 4k 51.5 / 50.5, 16k 53.4 / 52.7, 48k 62.1 / 58.0, 100k 86.9 / 65.7. Slots 28-0 against 34-29.

Note on section 8: "simulated 1660 Ti" hid 450 MiB from the KV code only. The number of expert slots there is that of the laptop's budget.

Checks: the byte check of section 8 also compares each row that the GPU stored: 21,000 stores and 7,000 reads through all events, no difference. The events, an image and a lease on the laptop's own card with the store at its new size: no failed allocation after the load.
