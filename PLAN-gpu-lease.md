# PLAN - GPU lease: pause generation and lend VRAM to another process

Companion to `PLAN-loop-guard.md` (the seam and the injection this reuses), `PLAN-mmproj-lazy-vram.md`
(the make-room sequence this reuses) and, outside this tree, `W:\Kyle_Shepherd\wisp\PLAN-butler.md`
(the voice assistant that needs it: its section 4.12, its phase 4, and the measurements in its section 12).
Same 6 GB VRAM laptop. Written against `master` at `f109b245a`; line numbers are approximate, function names
are exact. **Phases 1 and 2 are built (2026-11-28, uncommitted on `master`), see section 9 for what differs from
this design and section 8 for the measurements.** Phase 0 with the real Moonshine was not run (wisp is not in this tree).

---

## 0. What this document decides

Two features that share one mechanism:

1. **Generation control.** `pause`, `resume` and `interject` actions on the existing
   `POST /v1/chat/completions/control`, for one completion. `interject` closes the reply at a clean
   token, appends a system note carrying text the client supplies, and opens a new reply on the same
   stream. That is the loop guard's `note` intervention, triggered by the client instead of by a
   repetition monitor.
2. **GPU lease.** A server-wide `POST /gpu/lease`: stop decoding, free N bytes of VRAM by moving out
   the tenants that already step aside for an image encode, and hold that until the holder releases
   or the lease expires. What the holder does with the memory is its own business: Moonshine, COLMAP,
   anything. The server only promises the bytes are free and stay free.

The holder loads its own GPU service. Nothing here runs a second model inside this process. Hosting
Moonshine in ggml as an audio front end is a possible later step and is out of scope (section 7).

### 0.1 Why: what the voice butler measured (2026-11-27)

Wisp transcribes with Moonshine medium (PyTorch, bf16, ~0.5 GB) in its own process. The butler talks
to this server with Kyle's launch flags (Qwen3.6-35B-A3B-MTP UD-Q4_K_S, `-np 1`, hot store, MTP, hydra).
Both share the RTX 3060 Laptop.

| Measured | Result |
|---|---|
| Moonshine decode step, 35B idle | ~100 ms |
| Moonshine decode step, 35B generating | **290-530 ms**. Transcription falls behind (1.8 s queued), the server stops sending interims to catch up, and an interruption lands ~4 s after it was spoken |
| A second Moonshine process plus the 35B | transcription **stalls**. WDDM does not refuse the allocation; it pages to shared memory |
| Client-side interruption today (close the stream, append the note, new request) | works; the next request re-prefills **64-268 tokens**, and the cut lands where the client noticed, not where speech began |

So there are two separate costs. **Compute contention:** both models run kernels at once. Pausing
decode removes it, and that alone should restore the 100 ms. **Memory:** with Moonshine resident
for the whole session, the hot store is ~0.5-0.8 GB smaller than it could be. A lease removes that,
and the 35B gets the memory back whenever nobody is speaking.

### 0.2 The operation order this is built for

1. The butler is generating; its voice (TTS) lags the text a little.
2. Wisp's energy VAD hears speech start. It tells the butler (which pauses its voice and records how
   far playback got) and asks this server for a lease: `{"bytes": 800 MiB, "ttl_ms": 10000}`.
3. The server stops decoding at the next clean token, frees the bytes, and answers with what it freed.
4. Wisp moves Moonshine's weights from pinned host memory to the GPU (~0.5 GB, tens of ms) and
   transcribes with the GPU to itself. A long utterance renews the lease.
5. The line ends. Wisp moves Moonshine back to host memory, empties PyTorch's cache, releases the lease,
   and sends the transcript to the butler.
6. The butler decides how the paused completion continues. Echo or "okay": `resume`. "Stop": close the
   stream. Anything else: `interject` with the note text.
7. With no lease held, the server brings the KV cache and the hot store back and applies the pending
   action. The interjection splits at a token the server chose, so the next prefill is only the note.

**Why the butler, not wisp, resumes.** Only the butler knows what the line was (echo, backchannel,
stop, interjection) and what was heard. Every control call on a completion stays with the client
that owns it; wisp only ever holds the lease.

### 0.3 Phases

| Phase | What | Code | Decides |
|---|---|---|---|
| 0 | Measure: Moonshine with decode paused; its working set; weight upload time; what more hot store buys | none here | whether the lease is worth building after phase 1 |
| 1 | `pause` / `resume` / `interject` on the control endpoint | `server-context.cpp`, `server-task.h` | the interruption seam: next prefill in the tens of tokens |
| 2 | `/gpu/lease`: pause everything, make room, hold, expire, restore | `server-context.cpp`, `server.cpp`, `ggml-cuda.cu` (procs exist) | whether another process gets idle-speed GPU memory on Windows |
| 3 | Wisp and the butler use both | wisp repository only | the time from speech onset to the voice stopping, and to the new answer |

Do not start phase 2 before phase 0 says how much memory is worth lending. If pausing alone restores
Moonshine's speed and the hot store gains little from 0.8 GB, phase 2 is a nice-to-have.

---

## 1. How the code works today (read this first)

### 1.1 The control endpoint
- `post_control` (`tools/server/server-context.cpp`, around line 9325) parses `{"id", "action", ...}` into
  a `SERVER_TASK_TYPE_CONTROL` task.
- The actions are `server_control_action` (`tools/server/server-task.h`, around line 58):
  `REASONING_END`, the realtime ones (`AUDIO_APPEND`, `AUDIO_COMMIT`, `AUDIO_END`, `TEXT_APPEND`,
  `RESPONSE_CREATE`, `RESPONSE_CANCEL`, `CLEAR`). `control_text` already exists on the task params.
- The handler (around line 5456) looks the slot up with `get_slot_by_cmpl_id`. `REASONING_END` acts
  on the live slot at once; realtime actions are pushed to `slot->rt`. Nothing pauses a chat completion.

### 1.2 The idle check: `update_slots()` (around line 5987)
- A slot that `is_processing()` but has `audio_wait` set counts as idle. That is the precedent for a
  paused slot: processing, with nothing to decode.
- When every slot is idle, the loop **refits the hot store** (`llama_expert_hotstore_refit`) and
  **unspills the KV cache** (`llama_kv_unspill(ctx, false)`). While a lease is held both must be
  suppressed, or the idle loop takes the lent memory straight back.

### 1.3 The make-room sequence: `encode_mtmd_chunk()` (around line 1425)
In this order, and back in the reverse order:

```
ubatch_step_aside.release(room)              // adaptive large ubatch's compute buffers, draft first
llama_expert_hotstore_free_bytes(ctx, room)  // hot store slots
llama_kv_spill(ctx, room)                    // KV layers to host memory
...
llama_kv_unspill(ctx, true)                  // force: the other half of a spill
ubatch_step_aside.restore()
llama_expert_hotstore_refit(ctx)
```

Declared in `src/llama-ext.h` (around lines 140-170), with `llama_vram_free()` (the least free of any
GPU of the context). Costs measured in `PLAN-mmproj-lazy-vram.md` 7.4: a hot store drop and refit
~0.6 s at any size; a KV round trip 0.3 s at 8k context, 1.5 s at 60k, 2.3 s at 100k. Hot store first
because it is cheaper. On Windows the hot store sizes its drop on the driver budget (`cudaMemGetInfo`),
which can read ~500 MiB higher than NVML; `llama_vram_free()` counts both (7.4).

### 1.4 The CUDA pool
`ggml_backend_cuda_pool_stats`, `ggml_backend_cuda_pool_reserve` and `ggml_backend_cuda_pool_trim`
(`ggml/src/ggml-cuda/ggml-cuda.cu`, around lines 7470-7500, behind `ggml_backend_reg_get_proc_address`)
already exist. `trim` unmaps the VMM pool's physical memory when nothing in it is used. Without a trim,
memory freed by the ops stays mapped to this process and another process cannot have it.

### 1.5 The loop guard's injection
- The trip is acted on in `update_slots()` (around line 6299): only for a slot in
  `SLOT_STATE_GENERATING` with `guard.trip_pending` set **and `spec_draft` empty**. No draft is in
  flight there.
- `guard_act()` (around line 4057) builds the note with `guard_frame()` (around line 3724) and checks
  `guard_seam_ok()` (around line 3587): the reply must not end in whitespace (the template trims it),
  and the closed reply must re-tokenize to what was generated. If not, it waits for the next token, up
  to 32.
- `guard_inject()` (around line 3643) restarts the grammar, appends the frame to the slot, and emits
  the `loop_guard` `note` event (around line 3681) that the client splits its history on.
- `guard_push()` (around line 3519) clears `trip_pending` on a phase change (thinking to content to
  tool call).
- It all depends on the template probe (`guard_probe_template`) having passed at startup, with a
  `*-loop-guard.jinja` template.

---

## 2. Design

### 2.1 Generation control (phase 1)

Three new `server_control_action` values, valid for a streamed chat completion (not a realtime slot):

| Action | Effect |
|---|---|
| `pause` | The slot stops being scheduled at the next point where the loop guard could act (generating, no draft in flight). It stays `is_processing()`, counts as idle like `audio_wait`, and keeps its HTTP stream open. The stream gets a top-level `"control": {"event": "paused", "n_decoded": N}` chunk so the client knows exactly which tokens came before the pause. |
| `resume` | Clears the pause. Decoding goes on as if nothing happened. |
| `interject` + `text` | Clears the pause and arms an injection of `text` as a system note, with the loop guard's machinery: `trip_pending`, `n_wait = 0`, a new `interject` flag on `slot.guard`, `note = text`. |

How `interject` differs from a loop-guard trip (the phase 4 sketch in PLAN-butler):
1. No reflection, whatever `--loop-guard` says; `think_after` off, so the reply after the note answers at once.
2. Not counted against `loop_guard.n_max`.
3. `guard_push()` must not clear `trip_pending` on a phase change while `interject` is set: an
   interjection that arrives mid tool call waits for the call to finish being written, then acts.
4. The `note` event carries `"source": "interject"`.
5. It works with `--loop-guard off` or `log` too, as long as the template probe passed. Check that
   `guard_probe_template` runs whatever the mode; refuse `interject` with a clear message when it did not.

**Where the seam lands.** If the pause point is a clean seam, the note goes in right there and nothing
more is generated. If not, decoding resumes and the note goes in at the first clean token, at most 32
later. Those tokens stream to the client before the note event. The client keeps them in its history
(the history is append-only), and its voice has already been flushed, so nobody hears them.

**If the reply ends first** (`finish_reason` before a seam is found), nothing is injected and the
control call has already returned success. The client then falls back to its own append, the path
wisp uses today. A field on the finish chunk (`"interject": "not_applied"`) makes that explicit
rather than inferred.

A paused completion has no time limit of its own. If the client goes away, the closed connection
releases the slot as it does today.

### 2.2 The GPU lease (phase 2)

Server-wide, one lease at a time:

```
POST   /gpu/lease          {"bytes": N, "ttl_ms": T, "holder": "wisp-asr"}
   ->  {"lease": "<id>", "freed": F, "vram_free": V, "budget_free": B,
        "expires_in_ms": T, "took_ms": t, "partial": F < N}
POST   /gpu/lease/<id>     {"ttl_ms": T}                  renew
DELETE /gpu/lease/<id>                                     release
GET    /gpu/lease                                          status
```

**Grant** (a task on the main loop, so no decode is in flight by construction):
1. Mark the lease active. Every generating slot pauses as in 2.1 (`paused_by_lease`, separate from a
   client's own `pause`).
2. Make room for `N + margin` with the sequence of 1.3, for the target and the draft contexts.
3. Trim the CUDA pools of every backend this process holds (target, draft, mmproj), with
   `ggml_backend_cuda_pool_trim`.
4. Measure `llama_vram_free()` and the driver budget, and answer. If less than N came free, still
   grant, with `partial: true` and the real figure: the holder decides whether it can work with that.

**While held:** no refit and no unspill in the idle path (1.2). New completions queue until release.
An image encode refuses with a clear error rather than taking the lent memory.

**Release** (or expiry): the restore half of 1.3, then un-pause the slots that `paused_by_lease`, and
apply any `resume` or `interject` that arrived meanwhile. A slot a client paused itself stays paused.

**Expiry:** checked every loop iteration and on a timer while idle. An expired lease is released
with a warning naming the holder. A holder that crashes therefore cannot park the model for longer
than its TTL.

**A second request** while a lease is held: `409` with the holder and expiry.

### 2.3 The holder's side (wisp; not in this tree)
- Keep the service's weights in **pinned host memory**, so moving them to the GPU after a grant is a
  DMA copy (phase 0 measures it).
- After the grant, check `torch.cuda.mem_get_info()` against what the service needs before loading.
  Do not trust the absence of an error: WDDM pages instead of failing.
  **Measured 2026-11-28: this does not work on Windows**, another process's `cudaMemGetInfo` does not see the
  server at all (section 8). Use the grant's own figures, or NVML.
- Before releasing: weights back to host, `torch.cuda.empty_cache()`, or PyTorch's caching allocator
  keeps the memory charged to wisp and the refit finds nothing to take back.
- Renew at half the TTL while the utterance lasts.

### 2.4 Windows specifics
- WDDM over-commits instead of failing, so every step above checks free memory and none of it relies
  on an out-of-memory error. This is the trap behind the two-Moonshine stall.
- The driver budget and NVML disagree by about 500 MiB (`PLAN-mmproj-lazy-vram.md` 7.1, 7.4). The
  grant reports both.
- **Open:** does memory this process frees appear in another process's `cudaMemGetInfo` at once, or
  only after a delay? Phase 0 measures it.

---

## 3. Phase 0: measure first (no code in this tree)

1. **Pause alone.** Moonshine decode step with the 35B idle, generating, and paused (simulate pause by
   sending no request). If paused equals idle (~100 ms), phase 1 fixes the contention by itself.
2. **Moonshine's working set.** `torch.cuda.max_memory_reserved()` over a 30 s utterance, medium bf16,
   on wisp's 6 s rolling window. This is the N a lease asks for.
3. **Weight upload.** Pinned host memory to GPU for the ~0.5 GB of weights, and back. Expect tens of ms.
4. **What the hot store buys.** Generation tok/s on a fixed prompt with the hot store at its usual size
   and at that size plus N. If the difference is small, the lease is about stability (no paging) rather
   than speed.
5. **Cross-process visibility.** A tiny test program: this process frees N (by a debug hook on
   `llama_expert_hotstore_free_bytes`, or `LLAMA_DEBUG_VRAM_HOG_MIB` in reverse), and a second process
   polls `cudaMemGetInfo`. How soon does it see the memory?

Write the numbers into section 8 and revise phase 2 by them.

---

## 4. Phase 1: generation control

1. `server-task.h`: add `SERVER_CONTROL_ACTION_PAUSE`, `_RESUME`, `_INTERJECT`.
2. `post_control`: accept `"pause"`, `"resume"`, `"interject"` (requires `"text"`).
3. The control handler: for a chat completion (`!slot->rt`), set `slot.pause_pending`, clear `slot.paused`,
   or arm the injection (`guard.note`, `trip_pending`, `n_wait = 0`, `interject = true`). Refuse
   `interject` when the template probe did not pass.
4. `update_slots()`: act on `pause_pending` at the loop guard's call site (generating, `spec_draft`
   empty): set `paused`, emit the `paused` chunk. Skip paused slots when building the batch, and count
   them as idle in the idle check.
5. `guard_push()`: keep `trip_pending` across a phase change while `interject` is set.
6. `guard_act()`: with `interject`: no reflection, no `n_max` count, `think_after` off,
   `"source": "interject"` on the event. Clear `interject` after the injection.
7. The finish chunk: `"interject": "not_applied"` when an armed interjection never found a seam.

**Tests**, on the rig of PLAN-loop-guard 8.6 (CPU build, Qwen3.5-0.8B, the loop guard template), with
a scripted client:
- pause, then resume: the full reply is identical, token for token, to an unpaused run with the same seed;
- pause, then interject, in content and in thinking: the next request's `prompt_n` is in the twenties,
  the same as after a loop guard note;
- interject while a tool call is being written: the call completes, then the note;
- interject with the reply already at its end: `not_applied`;
- pause with MTP and with hydra on: no draft in flight at the pause, and resume is correct.

**Exit:** on the laptop with Kyle's flags, a butler interruption made through `interject` re-prefills
tens of tokens, against 64-268 for today's client-side cancel.

---

## 5. Phase 2: the lease

1. `server.cpp`: routes for `/gpu/lease`.
2. `server-context.cpp`: a lease struct on the context (id, holder, bytes, expiry, what was moved);
   grant and release as tasks on the main loop; expiry check in `update_slots()` and the idle wait.
3. The idle path in `update_slots()`: no refit and no unspill while a lease is held.
4. Pause every generating slot on grant with `paused_by_lease`, reusing phase 1's pause.
5. Factor the make-room and restore halves of `encode_mtmd_chunk()` into a helper both callers use, so
   the order (and its measured reasons) lives in one place.
6. Pool trim on every CUDA backend of the process at grant.
7. Refuse an image encode while a lease is held.

**Tests:** grant, then a second process allocates N and runs a Moonshine-sized workload at its idle
speed; release, and the 35B's tok/s is back within ~1 s (the hot store refit); expiry with a holder
killed mid-lease; a lease requested during a long prefill (granted between ubatches, or after: measure);
partial grant with the KV cache already large.

**Exit:** Moonshine medium in wisp runs at its idle decode speed during every utterance while the
butler's model is loaded, and between utterances the hot store holds what it would without Moonshine.

---

## 6. Phase 3: wisp and the butler (in the wisp repository)

- Wisp broadcasts its VAD onset to viewers, holds the lease for the length of an utterance, moves
  Moonshine in and out, and renews.
- The butler, on onset: pauses its voice and sends `pause`. On the line: classifies it, then sends
  `resume`, closes the stream, or sends `interject` with the note (PLAN-butler 4.6 texts).
- Measure: speech onset to the voice stopping (target well under 0.5 s, from the VAD rather than from
  a transcript), onset to the new answer's first sound, and `prompt_n` after each kind of interruption.

---

## 7. Considered and not chosen

| Option | Why not |
|---|---|
| Moonshine converted to GGUF and run inside this process as an "audio mmproj" | Kyle, 2026-11-27: the transcript has to go to the harness, which decides what it is, not straight into the model's context the way image tokens do. A clever idea for later; not this plan. Qwen3.6 has no audio projector to feed Moonshine frames into either, so it would be an ASR front end hosted here, not an mmproj |
| Rely on out-of-memory to arbitrate | WDDM pages to shared memory instead of failing: the two-Moonshine stall |
| CUDA MPS | Not available on Windows |
| CUDA stream priorities | Only within one process |
| Client-side cancel only (what wisp does now) | Works, but costs 64-268 tokens of prefill per cut and cannot stop decode before a transcript exists |
| `/v1/realtime` with `response.cancel` | Holds its conversation in the server and is built for models that hear audio themselves; the butler owns its history and talks `/v1/chat/completions`. Its cancel-on-a-held-slot is close in spirit to `pause` and is worth reading before phase 1 |

---

## 8. Measurements

Fill in as phases land: date, what, on which box and model, what it changed.

| Date | Phase | Measured | Result | Changed |
|---|---|---|---|---|
| 2026-11-28 | 1 | CPU build `build-lg`, Qwen3.5-0.8B, loop guard template, `--loop-guard log` and `off`, `toolbag/tests/gpu_lease/ctl_test.py` | pause 2 s then resume: reply identical to an unpaused run (greedy), no token while paused, `paused` event at n_decoded 41-42. Interject in content and in thinking: one `note` event with `source: interject`, the reply after it answers the note, **follow-up `prompt_n` = 22** (cache 112-174). JSON schema reply: `interject: not_applied`, no note. Tool call being written: no note inside it, `not_applied`. With `--loop-guard off` and thinking: refused without `reasoning_control`, works with it (note in thinking, prompt_n 22) | built as section 9 |
| 2026-11-28 | 2 | laptop, `build-lease` (separate CUDA build of this work), Qwen3.6-35B-A3B-MTP UD-Q4_K_S with Kyle's flags (`toolbag/tests/gpu_lease/srv35lease.sh`), 800 MiB lease | **first run crashed**: illegal memory access in the MTP draft's first decode after the release, also with a 1 MiB lease (no hot store change). Cause: `ggml_backend_cuda_pool_trim()` unmapped scratch that captured CUDA graphs replay. Fixed (9.3); after the fix, leases of 1 and 800 MiB during a generation resume cleanly. Grant: hot store 32 -> 20 slots, free 649-719 -> 1493-1564 MiB (budget 905-952), **209-355 ms**; release (refit) **237-327 ms** | 9.3 |
| 2026-11-28 | 0 (proxy) | same server; `holder.py` stand-in for wisp (480 MiB bf16 weights in pinned memory + 200 MiB work, per step an encoder pass of 256 rows and 30 decoder tokens with a host sync each, not Moonshine) via `bench.py` | step median: server idle **139 ms**; next to a generation **~1570 ms** (2 steps; a 20-step run did not finish in 600 s: the stall wisp saw); generation **paused by `pause`: 133 ms**; under a **lease: 137 ms**. Lease costs: grant round trip 389 ms, weights in 44 ms, out + `empty_cache()` 5 ms, release round trip 239 ms, first token 297 ms after the release (88 ms after a plain `resume`), generation 45 tok/s in the first 2 s and 55 tok/s after (55 before). A light step (one token, 4 ms) showed no contention at all: the 35B leaves the GPU idle most of the time, small steps fit in the gaps | pause alone removes the contention (section 0.3: the lease is about memory) |
| 2026-11-28 | 0 (item 5) | same | **On WDDM another process's `cudaMemGetInfo` does not see this process at all**: the holder read ~5090 MiB free while the 35B held 5.1 GB, and the same before and after a grant that freed 845 MiB (NVML / nvidia-smi saw it at once). Section 2.3's "check `torch.cuda.mem_get_info()` before loading" cannot work on Windows: trust the grant's `vram_free` / `budget_free`, or read NVML (`pynvml`). Also, here `budget_free` (cudaMemGetInfo in the server) read **~600 MiB lower** than `vram_free`, the opposite of `PLAN-mmproj-lazy-vram.md` 7.4; `partial` now uses the smaller | 9.2 |
| 2026-11-28 | 2 | same | after the release with the holder process still alive, the refit left 1299 MiB free (649 before the grant): the holder's CUDA context and caching allocator stay charged until the process exits, so the hot store came back short for the rest of that reply (the idle refit takes it back once nothing runs) | open, see 9.4 |
| 2026-11-28 | 3 | laptop, `build-lease` on :8081 with Kyle's flags; wisp (Moonshine medium, GPU) holding a 256 MiB lease while anyone speaks, the butler pausing on wisp's VAD onset and cutting in with `interject`; Kokoro audio fed in as a phone (`interrupt_probe.py`) | Moonshine decode **110-130 ms** during the butler's replies (290-530 ms without). Generation paused **0.2-0.3 s** after speech began (~4 s before, when the pause waited for a transcript). An interjection landed on the stream ("interjected on the stream", no second request); "Stop" silenced it when its line finalized. Grants 306-542 ms server side, 290-584 MiB freed. **Holding the lease 2 s after speech delayed every answer** (first words 2.2-2.8 s after the line instead of ~1 s, first sound 4.6-5.3 s): the model cannot answer until the lease is back. With release as soon as no line is open and transcription has caught up (+0.3 s): first words 1.0-1.5 s | wisp's tail 2.0 -> 0.3 s. First sound is now bounded by Kokoro on a long first sentence (3.4-3.8 s synthesis), a butler matter |
| 2026-11-28 | 3 | same, with wisp moving Moonshine's weights out between utterances (pinned host copy, `offload` before the release, reload after the grant) | reload 47-62 ms (one 235 ms), offload 15-47 ms; transcripts identical. Hot store: **23 slots with Moonshine resident, 32 once wisp offloaded it at startup**, then **27 after the first utterance** and stable there: the release left 938 MiB free by NVML but the driver budget at 369 MiB, so the refit stops at 27. Moonshine's process keeps ~350 MiB charged after `empty_cache()` (CUDA context, kernels loaded on first use, library handles), which is 9.4's "holder's CUDA context" | Net +4 slots over a resident Moonshine. The other 5 need the GPU work in a child process that exits, if they are worth it |
| 2026-11-28 | 2 | CPU rig | grant/status/renew/release, 409 on a second grant, 404 on a wrong id; a generating reply is paused by the lease and resumes at release, reply identical to an unpaused run; a client pause survives the release; an interjection sent during the lease goes in after the release (prompt_n 22); expiry with a running reply and with nothing running (idle tick): released after ~2.0 s for a 1.5 s TTL; a completion sent during the lease waits and runs after the release | built as section 9 |

---

## 9. What was built (2026-11-28)

Uncommitted on `master` (main folder). Test rig and its README: `I:\Kyle_Shepherd\toolbag\tests\gpu_lease\`.

### 9.1 Phase 1: pause, resume, interject

- `server-task.h`: `SERVER_CONTROL_ACTION_PAUSE`, `_RESUME`, `_INTERJECT`. `post_control` maps `"pause"`, `"resume"`, `"interject"` (needs `"text"`).
- Slot state: `pause_pending`, `paused` (the client's), `paused_by_lease` (phase 2), `is_paused()`. A paused slot is skipped in the generating loop, the prompt loop, the TTS and realtime loops, and counts as idle.
- The pause lands at the loop guard's call site in `pre_decode()` (generating, `spec_draft` empty, not paused): the token that waits is decoded on resume, so a resumed reply is the same reply.
- Stream events: a chunk with no text and a top-level `"control": {"event": "paused" | "resumed", "source": "client" | "lease", "n_decoded": N}`, for OAI chat and native streams only (`send_control_event()`). Other response formats pause without the event.
- Interject arms the loop guard's injection (`guard.interject`, `trip_pending`, `n_wait = 0`, `note`): no reflection, not counted in `n_notes`, `guard_think_after()` false, `"source": "interject"` on the note event. It clears a client pause. `guard_push()` keeps `trip_pending` across a phase change while `interject` is set.
- **Differences from section 2.1:**
  1. **A tool call never gets the note after it.** In the forced phase (tool call, or the reasoning budget closing the thinking) `guard_act()` waits without counting `n_wait`. A lazy tool-call grammar stays triggered to the end of the reply, and the next message has to be the tool result anyway, so an interjection during a tool call ends as `not_applied`. The butler appends its note after the tool result itself.
  2. **The phase must be known.** Without the loop guard, the budget sampler (which tells thinking from content) exists only with `reasoning_control`. `interject` on a reply that may think is refused unless the request had `"reasoning_control": true`, or the server runs `--loop-guard log` or higher (which sets it). The template probe runs whatever the mode; `interject` is refused when it failed.
  3. A request with several slots on one completion id (hydra heads): `pause` and `resume` act on all of them, `interject` is refused.
  4. No room in the context for the note: the reply goes on and ends `not_applied` (the loop guard stops the reply instead).
  5. Refused while the loop guard reflects on the reply.
- `not_applied`: `"interject": "not_applied"` on the finish chunk (stream), at the top of the response (non-stream chat and native).

### 9.2 Phase 2: the lease

- Routes (`server.cpp`): `GET /gpu/lease`, `POST /gpu/lease`, `POST /gpu/lease/:id`, `DELETE /gpu/lease/:id`. The router answers 501: a lease belongs to a model instance. A second grant is 409 (`ERROR_TYPE_CONFLICT`, new). A wrong id is 404, but the HTTP layer's error handler rewrites every 404 body to "File Not Found"; the status is what to check.
- `ttl_ms` defaults to 10000 and is clamped to 100-600000.
- Grant (`gpu_lease_grant()`, a task on the main loop): pause every processing slot (`paused_by_lease`, any state: a prefill stops between two batches); trim the CUDA pools (`llama_pool_trim()` for target and draft, `mtmd_pool_trim()` for the mmproj, both new); make room for `bytes + --kv-spill-margin` with `vram_step_aside` on the target (large ubatch, hot store, KV), then `llama_kv_spill()` on the draft; trim the target pool again (a spill reserves the graph). The answer is the status plus `freed` (`vram_free` after minus before), `partial` (the smaller of `vram_free` and `budget_free` is under `bytes`), `took_ms`. `vram_free` is `llama_vram_free()`, what the KV spill counts; `budget_free` is `cudaMemGetInfo` in the server process, through `ggml_backend_dev_memory`. On the laptop `budget_free` read ~600 MiB lower (section 8). Both are null without a GPU.
- While held: the idle path does not refit or unspill; a new completion (any slot task) is deferred, so no image encode can run either (no separate refusal needed); interjections and pauses are recorded and act after the release.
- Release (`gpu_lease_release()`): draft unspill, `vram_step_aside::restore()` (KV unspill forced, ubatch restore, hot store refit), unpause the `paused_by_lease` slots (a client pause stays; a client pause sent during the lease takes hold at once if the slot is at a clean point), and re-queue the deferred tasks.
- Expiry: checked at the top of `update_slots()`; while the queue is idle, a new `server_queue::on_idle_tick()` hook (once a second, in the wait loop) wakes the loop when the lease is due. Granularity ~1 s. If the server enters its sleep state with a lease held, the lease is dropped with a warning.
- `vram_step_aside` (new, next to `ubatch_step_aside`) holds the make-room order and its restore for `encode_mtmd_chunk()`, `process_mtmd_run()`, `process_mtmd_group()` and the lease. Their log lines are unchanged.

### 9.3 CUDA: a pool trim drops the captured graphs

`ggml_backend_cuda_pool_trim()` (`ggml-cuda.cu`) now clears the backend's `cuda_graphs` when the trim unmapped anything. A captured CUDA graph replays the scratch addresses its kernels got from the VMM pool at capture time; after `unmap()` those addresses have no physical memory, and the next replay (same graph uid, so no property check) is an illegal memory access. The next launch of each graph recaptures it. Before this, only the mmproj trimmed its pool (after a lazy encode, with its scheduler reset), so nothing replayed a trimmed graph.

### 9.4 Open

- **Phase 0 with the real Moonshine** (items 2-4: its working set, its upload time, what the hot store buys). The proxy says pausing is enough for the compute side; the memory side needs wisp's numbers.
- **The holder's CUDA context.** A PyTorch process keeps its context (a few hundred MiB) and whatever the caching allocator holds until it exits, and WDDM charges it to the device while the 35B refits. If the butler should get the full hot store back between utterances, wisp has to run its GPU work in a short-lived child process, or accept the smaller store.
- Kyle's `build-cuda` was not touched. The fork's other GPU builds (home server) need the 9.3 fix before they run a lease.

---

## 10. Phase 4: the weights can leave too (2026-12-27)

Asked for by Kyle after toolbag's MOSS painter: a lease next to Qwen4-35B-A3B freed about 2 GB and left 3 GB behind, most of it the weights that are
not experts (attention, `output`, gates: 2.3 GB). The native painter (mossimage.cpp) needs 2.7 GB for a 1 megapixel picture and up to 4.9 GB for an edit.

### 10.1 Design

- **Opt-in twice.** `--gpu-lease-weights` when the server starts (the weights must be allocated in a way that can be lent), and `"weights": true` in the
  `POST /gpu/lease`. Even then they go last, only when the ubatch buffers, the hot store and the KV cache did not free `bytes`. A lease for
  Moonshine (256 MiB) never touches them. The grant's answer has `"weights": <bytes lent>`.
- **Same addresses.** With the flag, weight buffers are a reserved virtual range with memory mapped into it (`ggml-cuda-evict.inc`), as the scratch pool
  is. Lending copies the range to host memory and unmaps it; the release maps new memory at the same place and copies back. No `tensor->data`
  changes, so graphs, views and schedulers need to know nothing. Captured CUDA graphs are dropped all the same (9.3).
- **Host memory:** as much as is lent, only while the lease lasts. The copy is taken from the device, not read from the file again: it is exact whatever the loader did.
- **Order.** Grant: pools, ubatch, hot store, KV, weights. Release: weights first, then the rest as before.
- **A holder that does not let go.** The release (or the expiry) waits for the memory, tells the log every ten seconds, and gives up with an abort after two
  minutes: without weights the server can do nothing.
- Not for HIP, not with `GGML_CUDA_P2P`, not for buffers under 8 MiB: those stay where they are.

### 10.2 Files

`ggml/src/ggml-cuda/ggml-cuda-evict.inc` (new), `ggml-cuda-devlaunch.inc` (evict and restore), hooks in `ggml-cuda.cu`; `src/llama-lease.{h,cpp}` (new), hooks in
`llama-model.*`, `llama-context.h`, `llama-ext.h`; `server-context-control.inc` (grant and release), one field in `server-task.h`, the flag in `common/arg.cpp`.
Test: `toolbag/tests/gpu_lease/weights_test.py PORT`. `ninja-build.bat` builds with several nvcc at once (the Visual Studio generator runs one).

### 10.3 Measured

2026-12-27, laptop (RTX 3060 6 GB, on mains), Qwen4-35B-A3B UD-Q4_K_S with Kyle's launch line plus `--gpu-lease-weights`:

| What | Result |
|---|---|
| lease of 5000 MiB, as before | 1.9 GB freed, 3298 MiB still in use on the card |
| the same with `"weights": true` | **4.3 GB freed, 940 MiB in use** (2358 MiB of weights moved out) |
| grant / release | 0.6-1.0 s / 0.8-0.9 s, against 0.2 s / 0.4 s without the weights |
| replies after the weights were away | word for word the same, also when the lease came in the middle of the reply, after an expired lease, and after a holder that let go 4 s late (`weights_test.py`, with `-ehs 0 --spec-type none`) |
| contract tests (`ctl_test.py`: lease, lease_client_pause, pause_during_lease, expiry, expiry_idle, queued) | all pass |

- **Why the integrity test needs other flags.** With the hot store and MTP this server does not repeat its own greedy reply even without any lease, so
  comparing replies says nothing there. The code that moves the weights is the same in both.
- With `-ehs 0` the fit puts 4150 MiB of weights on the card, and all of them move.
- A holder that keeps the memory too long can leave the KV cache in host memory after the release ("NOT back" in the log). It comes back when idle, as before.

### 10.4 Open

- Not tried: the home server, two models at once, a lease while hydra heads run.
- The host copy is ordinary memory. Pinned memory would copy faster, but pinning 2.4 GB takes longer than it saves for one lease.
