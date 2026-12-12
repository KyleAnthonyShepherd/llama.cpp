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

A rule naming a drafter that is not loaded falls back to `default`. Depth is capped by the tier
limit (`PLAN-adaptive-draft-width.md` section 5.2: width 3 under `-ehs`, a correctness bound).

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
design. Gate first: DFlash2 must beat MTP n3 in its region by more than its activation costs.
On this laptop step 0 says it does not (section 7.1), so step 4 waits for the gate to open
(tier limit lifted, or a box with more VRAM).

**Step 5 - learn it.** Per `(region, drafter, depth)`: running acceptance and step time, kept
across requests (this fixes the adaptive-width warm-up, its section 7.1 item 2); pick the best
expected tokens per second with a little exploration. Hand rules and tool-definition keys become
priors that the stats can overrule only after enough steps.

## 6. Risks

- **Output must not change.** Speculation is exact, so any byte difference at temp 0 between
  policy and fixed n1 is a bug.
- **Tier limit.** Depth 3 is the widest safe draft under `-ehs`; DFlash2 blocks are 8, so it drafts
  at most 3 there.
- **Region tracker drift.** A missed `</parameter>` leaves the slot in the wrong region for the rest
  of the answer: wrong speed, never wrong output. Reset at each `<tool_call>` and each `</tool_call>`.
- **Sync cost of a loaded but idle drafter** (step 4), paid on every token.
- **VRAM.** Every resident drafter takes hot store slices from all tokens; on 6 GB that is the
  dominant cost, which is why steps 2-3 come first.

## 7. Step 4 design: a lazy DFlash2 drafter

### 7.1 What step 0 says about it on this laptop

Step 0 (2026-12-12, `toolbag/tests/qwen4/mtp1207`, `summary_s0.py`; 9 arms x 2 passes, Kyle's
flags, greedy). Step cost from the totals: ~40 ms with no draft, 65 ms at k=1, 85 at k=2, 100 at
k=3 (MTP; DFlash2 k=3 ~98 ms). In `write_file.content`, MTP n3 accepts 0.88 and DFlash2 n3 0.84,
37.7 vs 38.7 t/s pooled: a tie, with DFlash2 resident the whole time.

DFlash2's strength is its 8-token block, and under `-ehs` a verify batch over 4 tokens bypasses
the expert tier: stock `mul_mat_id` reads every selected expert from host RAM
(`PLAN-adaptive-draft-width.md` 5.2). Step 0 shows the same thing for n-gram drafts, which ran
up to 48-64 tokens, were ~all accepted, and still made the tool regions slower (18-29 t/s vs
37-45 for MTP n3). At width 3 DFlash2 has no edge over MTP. So the lazy drafter pays only if:
- the tier limit is lifted (the id compaction TODO, `src/llama-expert-tier.h:18-26`), letting
  DFlash2 verify 5-8 tokens through the hot store, or
- the box has room for the drafter and the hot store at once (the home server, or `-ehs 0`
  setups where width is not capped).

The design below is for that day. It is written so the activation cost can be measured before
any of it is built (7.5).

### 7.2 Lifecycle

| state | VRAM | what runs per token |
|---|---|---|
| cold | none; weights in pinned host RAM (431 MiB Q8_0) | target captures the 5 feature rows into a host ring (7.3) |
| warming | upload in flight on a side stream | MTP drafts; nothing waits |
| hot | weights + compute + its KV (window) | DFlash2 drafts in its regions; MTP stays in sync |
| cooling | as hot, for a grace period | MTP drafts; DFlash2 kept fed so a next region skips the upload |

- **Trigger early.** The region tracker knows the tool name at `<function=write_file>`, ~10-20
  tokens before `<parameter=content>`. The policy's `lookup` for any parameter of the current tool
  returns a DFlash rule, so warming starts at the function marker. At ~2.8 GiB/s (the hot
  store's measured host->device rate) 431 MiB is ~150 ms, about the tool head and path at
  30-40 t/s. If it is not hot in time, MTP keeps drafting; the policy falls back per step.
- **Make room the way an image encode does.** Use `vram_step_aside`
  (`tools/server/server-context.cpp:1432`): `llama_expert_hotstore_free_bytes(ctx, need)` first.
  `need` is the weights plus the drafter's compute and KV, from the fit dry run at load (7.4).
  Never spill the KV cache for a drafter: if the hot store cannot give the room, stay cold.
- **Cool down with hysteresis.** Stay hot until the region has been left for N tokens or the
  request ends (agents often write several files in a row). Then free the weights and buffers and
  call `llama_expert_hotstore_refit`. A request that never hits a DFlash region never warms it.

### 7.3 Keeping a cold drafter in sync

DFlash conditions on target features of the recent context (its sliding attention window), which
it gets by feature injection after every verify. A cold drafter misses them, so:
- **The target always captures** the 5 tapped rows per accepted token (`attn_mix` source, the
  same tap `llama_set_layer_inp_attn_mix` turns on). It copies them async to a pinned host ring of
  the window size: about 5 x n_embd x 4 B per token, tens of MiB for the window, no VRAM, no sync
  point.
- **On warm-up**, one inject batch replays the ring into the drafter's KV, then it is current. This
  is the inject graph the reserve already sizes (`graph_reserve_impl(..., inject=true)`).
- **MTP keeps its own catch-up** as today; the two drafters never share a context.

### 7.4 What has to be built

- **A second draft context.** `common_speculative_init_result` makes one draft context today, the
  DFlash model's when `-md` is given, else MTP's (`common/speculative.cpp:3618-3660`). It needs two,
  each impl bound to its own. Only the DFlash one can be unloaded.
- **Unloadable model weights.** Load the drafter's tensors into a host buffer (pinned) and make the
  device buffer on warm-up. The mmproj does this for its weights under `--mmproj-weights-host`
  (`tools/mtmd/clip.cpp`, `compute_release()` for the compute side). For a llama_model it is new:
  a `llama_model_offload(model, bool)` that moves the weight buffers and keeps tensor pointers valid.
- **Fit.** It counts the drafter as cold: nothing resident except the feature ring (host). It also
  records the hot-state size so warming knows `need`. `common_fit_extra_model` stays a single
  model plus this note.
- **Flags.** `--spec-draft-lazy` (DFlash only), `--spec-draft-cooldown N`.
- **Trace.** The step trace gets the drafter state (cold/warming/hot/cooling) and the warm-up ms.

### 7.5 Measure before building

1. Feature capture cost with no DFlash at all: add the async copy of the 5 rows to the MTP arm,
   compare t/s (target: under 1 %).
2. Activation cost: time `llama_expert_hotstore_free_bytes` plus a 431 MiB pinned upload, and the
   refit after. Also the slices lost, x the 13 %/5-slices measured in section 1.
3. The ceiling: DFlash2 resident with the tier limit lifted (or `-ehs 0`, widths 5-8) in
   `write_file.content`, vs MTP n3. If that is under +15 % there, step 4 is not worth its code.
