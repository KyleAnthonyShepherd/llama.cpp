# PLAN - region-aware speculative drafting: pick drafter and depth by what the model is writing

Goal: one server that drafts each part of an answer with the drafter and depth that suit it -
MTP depth 1 for prose and thinking, MTP depth 2-3 for tool-call JSON, a copy drafter for text the
model repeats from its context, and DFlash2 for long code inside a `write_file` - chosen per
decode step, with an optional say-so from the tool definition (Kyle's idea, 2026-12-12).

Companion to `PLAN-adaptive-draft-width.md`, which built a per-step width controller for MTP
and found it ties the best constant because acceptance changes with *content*, and the controller
spends the fast phase learning it (its section 7.1). This plan keys the choice on content directly:
the server knows exactly which region every token is in, from the token stream, with no warm-up.

Model and box: Qwen4-35B-A3B UD-Q4_K_S, laptop RTX 3060 6 GB, `-ehs -1 -fitt 256`, Kyle's flags.
Numbers are **measured** (toolbag/tests/qwen4/mtp1207, 2026-12-11/12), **derived**, or **to measure**.

---

## 0. What this document decides

| Step | What | Code | Decides |
|---|---|---|---|
| 0 | Per-region acceptance and speed, every drafter and depth; `--spec-adaptive-width` baseline | debug log + scripts | which regions differ, and by how much |
| 1 | Region tracker in the server slot | ~150 lines | the input everything else uses |
| 2 | Depth policy per region, MTP only | ~80 lines + config | the cheap win (no VRAM) |
| 3 | Drafter choice per region among drafters that cost no VRAM (MTP, n-gram copy) | ~60 lines | copy regions |
| 4 | Lazy DFlash2 next to MTP: VRAM only while it drafts (section 7) | ~400 lines | gated, see 7.1 |
| 5 | Learned per-region stats, kept across requests | ~120 lines | replaces hand tables |

**Step 0 decides steps 3-5.** Step 4 in particular costs hot store slots on every token, so it
must earn them back on the regions it serves.

---

## 1. What is measured already

Tool calls (`tool_bench.py`, 5 scenarios, thinking off, greedy, 2 passes, t/s):

| drafter | weather x3 | search | edit_file | write_file | 9x read_file | total | hot store |
|---|---|---|---|---|---|---|---|
| none | 36/37 | 30/29 | 28/26 | 25/25 | 16/16 | 23.8 | 24 slices |
| MTP n1 | 46/41 | 36/32 | 36/33 | 36/36 | 17/20 | 31.0 | 19 |
| MTP n2 | 50/46 | 33/35 | 36/35 | 31/30 | 40/40 | 33.9 | 19 |
| DFlash2 n3 | 34/30 | 32/32 | 33/33 | 39/37 | 25/21 | 32.8 | 10 |

Acceptance on tool-call text: MTP n1 0.97-1.00, MTP n2 0.87-1.00, DFlash2 n3 0.45-0.84 (0.84 on
`write_file` code). Prose and code answers (`bench.py`, 6 prompts): MTP n1 ~33-35 t/s, n2 ~33-34,
n3 ~31; DFlash2 n3 (attn_mix) wins math and C++ (48 vs 42) and loses story, chat and long-context
prompts (29 vs 36, 35 vs 39, 22 vs 29).

What this says, **derived**:
- Regions differ a lot, and in a stable way: tool-call JSON is almost free to draft (MTP accepts
  ~all of it), prose is not. Depth 2 is right for tool calls, depth 1 for prose. One global depth
  leaves 5-10 % on one side or the other.
- DFlash2's only win over MTP is long code (`write_file` content, math, C++), +5-10 % over MTP n1
  there. Loaded, it costs ~9 hot store slices for *every* token; at 14 slices instead of 19, MTP n1
  ran 30.2 instead of 34.6 t/s (-13 %, measured). On this laptop DFlash2 next to MTP is a net loss
  unless most output is code in tool arguments. Step 4 is for a box with VRAM to spare.
- Text the model copies from its context (`edit_file` old_string copies lines of a file it just
  read; `read_file` paths repeat a listing) is the n-gram drafters' home ground: free, no VRAM,
  long exact matches. Not measured yet on Qwen4.

## 2. Regions

A region is what the next token belongs to, known from the tokens generated so far:

| region | Qwen4 marker (template line 70) |
|---|---|
| `thinking` | after `<think>`, before `</think>` |
| `content` | answer text outside a tool call |
| `tool_head` | from `<tool_call>` through `<function=NAME>` and the `<parameter=P>` lines |
| `tool_arg:NAME.P` | the value of parameter P of tool NAME, until `</parameter>` |

The Qwen4 syntax is plain text (`<tool_call>\n<function=write_file>\n<parameter=content>\n...`), so a
small state machine over the detokenized output tracks it exactly, per slot and per hydra head.
Other models: use the partial result of the chat parser that streaming already runs
(`task_result_state::update_chat_msg`, `tools/server/server-task.cpp:184`, `chat_session.feed`),
which knows the tool name and the argument being written; to measure its per-token cost first.

## 3. Policy

A table from region to `(drafter, depth)`, most specific match first:

```json
{
  "default":   {"draft": "mtp", "n_max": 2},
  "content":   {"draft": "mtp", "n_max": 2},
  "thinking":  {"draft": "mtp", "n_max": 2},
  "tool_head": {"draft": "mtp", "n_max": 3},
  "tool_arg":  {"draft": "mtp", "n_max": 3},
  "tools": {
    "write_file": {"content":    {"draft": "dflash2", "n_max": 3}},
    "edit_file":  {"old_string": {"draft": "ngram",   "n_max": 3},
                   "new_string": {"draft": "mtp",     "n_max": 2}}
  }
}
```

Where a rule can come from, highest priority first:
1. **The tool definition** (Kyle's idea): an extension key in the function object or in one
   parameter's schema, e.g. `"x-llama-draft": {"draft": "dflash2", "n_max": 3}` under
   `properties.content`. JSON Schema ignores unknown keywords, and MCP passes `inputSchema` through,
   so toolbag's own MCP servers can carry it with no client change.
2. **A server file**, `--spec-policy policy.json`, for tools whose definitions Kyle does not write.
3. **Built-in defaults** (`--spec-policy default`), the first five lines above, from step 0 (7.1).
   A rule's `n_max` is capped by `--spec-draft-n-max`, so run the defaults with 3.

A rule naming a drafter that is not loaded falls back to `default`. Depth is capped by
`--spec-draft-n-max`. (The old 4-token tier limit of `PLAN-adaptive-draft-width.md` 5.2 is gone
since `ea8c159b2`, 2026-11-10: cold draws take hot id -1, and the tier serves verify batches up
to the op-offload threshold, 127 tokens on the laptop.)

## 4. Where it hooks in

- **Depth** is already per sequence and per step: `common_speculative_draft_params::n_max`
  (`common/speculative.h:65`), honoured by the MTP loop (`common/speculative.cpp:2459`), set by the
  server from `slot.get_n_draft_max()` and the width controller `slot.spec_d.next()`
  (`tools/server/server-context.cpp:6845-6848`). The region policy sets it there.
- **Drafter choice**: `common_speculative_draft` tries the loaded drafters in fixed priority order
  and the first one with a draft wins (`common/speculative.cpp:3959-4010`); every drafter is told
  what was accepted, so all stay in sync (`:4029-4066`). Add a per-sequence preferred type to the
  draft params, tried first. MTP and the n-gram drafters can already be loaded together.
- **Two model drafters at once** do not exist: `common_speculative_init_result` makes one draft
  context, the DFlash model's when `-md` is given, else the MTP context
  (`common/speculative.cpp:3618-3660`), and fit takes one extra model (`common/fit.h:18`). Step 4
  needs a second context, the MTP impl on one and the DFlash impl on the other, and fit with two
  extras.

## 5. Steps

**Step 0 - measure per region (no feature code).**
- A debug log of every speculative step: slot, position, drafter, drafted, accepted, verify ms.
  Map positions to regions afterwards from the final text with the step 1 state machine, run
  offline in Python.
- Arms: MTP n1/n2/n3, `ngram-mod` and `ngram-simple` next to MTP, DFlash2 n2/n3 (attn_mix), and
  `--spec-adaptive-width` with n_max 3 (built for Qwen3.6, never run on Qwen4).
- Workloads: `tool_bench.py`, `bench.py`, and one real agent session replayed (Kyle's coding-agent
  traffic, thinking on), since thinking regions only show up there.
- Output: a region x drafter table of acceptance and tokens per second. **Gate:** if the best
  `(drafter, depth)` is the same for every region within 5 %, stop here and only retune the default.

**Step 1 - region tracker.** Per slot (and per hydra head), fed the text of each accepted token;
holds the region and, inside a tool call, NAME and P. Unit test it on recorded Qwen4 outputs,
including tool calls split across tokens in odd places.

**Step 2 - depth policy, MTP only.** Policy table, `--spec-policy`, tool-definition keys; the
server sets `n_max` per step from the region. Composes with `--spec-adaptive-width`: the region
gives the ceiling, the controller works under it. **Validate:** greedy output byte-identical to
fixed n1 (speculation is exact); tool bench >= fixed n2, prose bench >= fixed n1.

**Step 3 - copy drafter per region.** Load an n-gram drafter next to MTP; the policy picks it for
`edit_file.old_string` and other copy regions. Cheap, no VRAM. **Validate** as step 2, plus an
edit-heavy agent replay.

**Step 4 - lazy DFlash2 next to MTP** (Kyle, 2026-12-12: like the mmproj under
`--mmproj-weights-host --mmproj-compute-lazy`, in VRAM only while it drafts). Section 7 has the
design. Gate first: DFlash2 must beat MTP's best depth in its region by more than its activation
costs. On this laptop it does not, at width 3 or 6 (section 7.1), so step 4 waits for a box
where wide verifies are cheap.

**Step 5 - learn it.** Per `(region, drafter, depth)`: running acceptance and step time, kept
across requests (this fixes the adaptive-width warm-up, its section 7.1 item 2); pick the best
expected tokens per second with a little exploration. Hand rules and tool-definition keys become
priors that the stats can overrule only after enough steps.

## 6. Risks

- **Output must not change.** Speculation is exact, so any byte difference at temp 0 between
  policy and fixed n1 is a bug.
- **Wide verifies are expensive under `-ehs`**, though served by the tier: each extra token
  brings its own cold experts, computed on the CPU. Depth is a cost question (7.1), not a bound.
- **Region tracker drift.** A missed `</parameter>` leaves the slot in the wrong region for the rest
  of the answer: wrong speed, never wrong output. Reset at each `<tool_call>` and each `</tool_call>`.
- **Sync cost of a loaded but idle drafter** (step 4), paid on every token.
- **VRAM.** Every resident drafter takes hot store slices from all tokens; on 6 GB that is the
  dominant cost, which is why steps 2-3 come first.

## 7. Step 4 design: a lazy DFlash2 drafter

### 7.1 What the measurements say on this laptop (gate: closed)

Step 0 (2026-12-12, `toolbag/tests/qwen4/mtp1207`, `summary_s0.py`; 9 arms x 2 passes, Kyle's
flags, greedy). Step cost from the totals: ~40 ms with no draft, 65 ms at k=1, 85 at k=2, 100 at
k=3. In `write_file.content`, MTP n3 accepts 0.88 and DFlash2 n3 0.84, 37.7 vs 38.7 t/s: a tie,
with DFlash2 resident the whole time.

Deeper drafts (`run_deep.sh`, 2 passes, t/s with accepted tokens per step):

| arm | content | thinking | tool_head | tool_arg | write_file.content | all |
|---|---|---|---|---|---|---|
| MTP n3 | 24.9 (1.76) | 29.7 (2.22) | 33.5 (2.98) | 40.2 (3.00) | 43.2 (2.68) | 30.3 |
| MTP n4 | 22.7 (2.06) | 21.1 (2.82) | 34.4 (3.92) | 39.8 (4.00) | 35.3 (3.39) | 26.8 |
| MTP n6 | 19.1 (2.33) | 25.3 (3.24) | 29.4 (5.55) | 35.5 (5.94) | 36.4 (4.31) | 23.7 |
| DFlash2 n6 | 21.0 (2.30) | 22.3 (3.39) | 17.9 (1.44) | 21.6 (3.18) | 34.6 (4.43) | 22.9 |

The tier is not the limit (it serves verifies up to 127 tokens since `ea8c159b2`). The cost is:
every extra token in a verify routes to its own experts, and the cold ones run on the CPU. A step
at width 6 costs ~155 ms against ~85 ms at width 3, so even tool text accepted ~100 % at depth 6
(5.94 of 6) is slower than depth 3. DFlash2 at width 6 accepts 4.43 tokens per step in
`write_file.content`, its best region, and still loses to MTP n3 there by 20 %.

**So on this laptop step 4 does not pay:** DFlash2 resident loses (or at width 3 ties) its own
best region, and lazy loading only adds the warm-up. It becomes worth building where a wide
verify is cheap: experts resident (a bigger GPU, or a dense target), so step cost grows slowly
with width. Re-run `run_deep.sh` there first; build when DFlash2 n6 beats MTP's best depth in
`write_file.content` by more than ~15 %.

### 7.2 Split residency: inject resident, drafting weights lazy

The drafter's KV comes straight from the target features: the inject graph
(`src/models/dflash.cpp` `build_inject`) reads only `fc`, `enc.output_norm`, and each layer's
`attn_k`, `attn_v` and `attn_k_norm`. Of the 400 MiB of Q8_0 weights that is ~27 MiB. The KV
cache is 5 layers x 2048-token window x 2 KV heads x 128 x (K+V) in f16, ~10 MiB. Everything
else (Q/O, FFN, the conv projections, the 129 MiB vocabulary selector, ~370 MiB) is used only
when it drafts. So:

- **Always resident:** the inject weights, the KV, the inject compute buffer. The drafter is
  injected after every target batch as today, so it is always current: no replay and no feature
  ring.
- **Lazy:** the drafting weights. They live in a pinned host buffer. Warming allocates a device
  buffer, copies them in and points the tensors at it. Cooling points them back and frees it.

| state | VRAM | per token |
|---|---|---|
| cold | ~40 MiB + inject compute | MTP drafts; DFlash2 injects only |
| hot | + ~370 MiB weights + draft compute (24 MiB) | DFlash2 drafts in its regions |
| cooling | as hot, for a grace period | MTP drafts; a next region skips the upload |

- **Trigger early.** The region tracker knows the tool name at `<function=write_file>`, 10-20
  tokens before `<parameter=content>`. If the policy's rule for any parameter of the current tool
  is DFlash, warming starts at the function marker. At ~2.8 GiB/s (the hot store's measured
  host->device rate) 370 MiB is ~130 ms, about one and a half tokens. Until it is hot the policy
  falls back to MTP, step by step.
- **Make room the way an image encode does.** Call `llama_expert_hotstore_free_bytes(ctx, need)`
  (`tools/server/server-context.cpp:1432`, `vram_step_aside`) with `need` = lazy weights + draft
  compute. Never spill the KV cache for a drafter: if the hot store cannot give the room, stay
  cold.
- **Cool down with hysteresis.** Stay hot until N tokens after the region ends or the request ends
  (agents write several files in a row). Then free and `llama_expert_hotstore_refit`.

### 7.3 What has to be built

- **A second draft context.** `common_speculative_init_result` makes one draft context today: the
  DFlash model's when `-md` is given, else MTP's (`common/speculative.cpp:3618-3660`). It needs
  both, each impl bound to its own.
- **Placement at load:** the existing draft tensor overrides
  (`params.speculative.draft.tensor_buft_overrides`) put the drafting tensors in a host buffer.
  `--spec-draft-lazy` adds the regex for them, so fit measures the cold footprint with no new fit
  code.
- **`llama_model_lazy_load(model, bool)`** (llama-ext): allocate or free one device buffer for the
  host-placed tensors of a model, copy, swap `tensor->buffer/data`, and invalidate the graphs that
  read them (scheduler reset, CUDA graph re-capture). Returns the ms it took.
- **The DFlash impl** drafts nothing while cold (MTP drafts); `process()` (inject) runs always.
- **The server** owns the state machine: warm on a DFlash rule ahead, room from the hot store,
  cool-down counter, refit. Flags `--spec-draft-lazy`, `--spec-draft-cooldown N` (tokens).
- **Trace:** step lines get the drafter state and the warm-up ms.

### 7.4 Measure before building

1. Inject cost while cold: DFlash2 resident, `--spec-type draft-mtp,draft-dflash2` with a policy
   that never picks DFlash2, vs MTP alone (both injecting and MTP drafting, as cold would).
2. Activation cost: a 370 MiB pinned upload plus `llama_expert_hotstore_free_bytes` and the refit,
   and the slices lost while hot.
3. The ceiling: DFlash2 resident at widths 3 and 6 in `write_file.content`, vs MTP at the best
   depth there. If DFlash2 does not win its region by more than (2) costs over a typical region
   (300-1500 tokens), step 4 is not worth its code.
