# PLAN - busy indicator: show that the server is busy, and who is using it

Status: steps 1 and 2 are built (2026-12-28, branch `busy-indicator`), with the device name setting of step 3; section 9 says what differs from the design. The headers in wisp and toolbag (section 3.4) are not done. Planned against `master` at `7e85556f0`; line numbers are approximate, function names are exact.

## 1. The problem

The home server runs one slot (`-np 1`) and has many users: the web UI on several family devices, wisp (butler, family page, morning job, test pit scribe, Moonshine's GPU lease) and the toolbag tools that call the server back. When two of them meet, the second request is deferred inside the server and its client is told nothing. In the web UI that looks like "Processing..." for as long as the other request takes, the same as a hang.

Two questions to answer on screen:

1. Before sending: is the server busy, and with whose work?
2. After sending: am I being served, or waiting, and behind whom?

## 2. What exists already

| piece | what it gives | why it is not enough |
|---|---|---|
| `GET /slots` | `is_processing`, prompt and generated token counts per slot | no client name, no waiting requests, no lease; goes through the main loop, wakes a sleeping server and resets its idle timer |
| `/metrics` | processing and deferred counts | needs `--metrics`, counts only |
| `GET /gpu/lease` | the holder's name and the time left | leases only; also a main loop task |
| the reply's own stream | prompt progress, `paused` / `resumed` events | nothing is sent while the request is deferred |
| `ChatService.areAllSlotsIdle()` | used before a pre-encode | idle or not, nothing more |

The missing part is identity. The server sees every caller as the same: one shared API key, and behind nginx every address is 127.0.0.1. So callers have to say who they are, with a fallback for those that do not.

## 3. Design

### 3.1 Who is asking

Two optional request headers:

- `X-Client-Name`: text for people, e.g. `Butler`, `Test pit scribe`, `Kyle's laptop`. Percent-encoded UTF-8, control characters removed, cut to 64 characters.
- `X-Client-Id`: a random id the web UI makes once per browser. The server uses it only to answer "is this one mine" and never sends it out.

Without a name, fall back to a short label from the User-Agent: `iPhone browser`, `Windows browser`, `Python program`. So the feature is useful before any client is changed.

The name is a label, not proof: anyone with the API key can send any name. That is fine for a household and must not be used for permissions.

### 3.2 Server: an activity list

New fork-owned files `server-activity.{h,cpp}`, per the rules in FORK-SYNC.md: a small list behind its own mutex, with one entry per model request.

- **Lifetime**: the entry is owned by the response object (`server_res_generator`). That object already lives exactly as long as the request, including a resumable stream whose phone has locked, and a client that gives up while waiting. The entry leaves the list in its destructor, so there is no separate cleanup to forget.
- **Creation**: one line in each route that posts model work. `handle_completions_impl` covers chat, completions, responses, anthropic, infill and transcriptions; hydra, embeddings, rerank, TTS and decision get a line each.
- **Progress**: the tasks carry a `shared_ptr` to the entry (also in `add_child`). One hook in `update_slots()` copies each slot's state and token counts into its entry. Several slots of one request (hydra heads, `n` > 1) add up into one entry.
- **States**: `waiting` (posted, no slot yet), `reading` (prompt), `writing`, `paused`.
- **Lease**: `gpu_lease_grant()`, the renewal and `gpu_lease_release()` each update a lease field in the list, including the paths where a lease expires or the model unloads.

New route `GET /activity`, behind the API key like the rest:

```json
{
  "busy": true,
  "slots": 1,
  "requests": [
    {"id": 41, "client": "Butler", "mine": false, "kind": "chat", "state": "writing", "age_ms": 42000, "prompt": {"done": 6400, "total": 6400}, "generated": 310, "max": 800},
    {"id": 42, "client": "iPhone browser", "mine": true, "kind": "chat", "state": "waiting", "age_ms": 9000, "ahead": 1}
  ],
  "lease": null,
  "last": {"client": "Test pit scribe", "ended_ms_ago": 15000}
}
```

- It reads the list directly and never posts a task. It therefore answers while the main loop is held up (a lease grant, a slot save, a KV growth), which is when the question matters most, and it neither wakes a sleeping server nor resets its idle timer (`create_response(true)`).
- `ahead` is the number of earlier requests still open. It is a good guess and not a promise: a request pinned to a slot can go first.
- **Never in the answer**: prompts, replies, conversation ids. A conversation id is enough to read that chat's stream through `/v1/stream`, so listing it would let one family member's browser open another's reply.

Why not extend `/slots`: it is upstream's format, it has the main loop and sleep problems above, and requests that wait have no slot to be listed under.

### 3.3 Web UI

**A. The waiting text (the most useful part).** While my reply has no progress yet and the server says my request is `waiting`, "Processing..." becomes for example:

- `Waiting for Butler (writing, 42 s so far)`
- `Waiting: 2 requests ahead, Test pit scribe is reading 43%`
- `Waiting: the GPU is lent to Moonshine`

Hook: `getProcessingMessage()` in `use-processing-state.svelte.ts`, which already feeds the reply and the compaction row.

**B. The chip.** In the row under the chat form, next to the hat and hydra chips, so it is seen before sending:

- idle, or only this chat is running: no chip
- someone else: a pulsing dot and `Busy: Butler`, with `+1` when more are open
- lease: `Busy: Moonshine (GPU)`

A click opens a small panel with one line per request: name, what it is doing, for how long, tokens. My own requests from other chats or tabs read "You, another chat". On a phone only the dot and the name show.

Sending is never blocked and never asks for confirmation. The chip informs, the server's queue does the rest.

**C. Name of this device.** One text field in the settings, stored per browser, sent as `X-Client-Name`. Empty means the User-Agent label.

**Polling.** A new `activity.svelte.ts` store asks `/activity` every 2 s while something runs or my request waits, every 10 s when idle, once at once when I send or come back to the tab, and not at all while the tab is hidden. Elapsed times tick in the page. A 404 (an upstream server) switches the feature off until reload. Polling rather than an event stream, because a stream holds one server thread and one of the browser's few connections for every open tab.

### 3.4 The clients

One header each. All optional, since the fallback label covers them until then.

| client | place | name |
|---|---|---|
| wisp butler, family page, morning job | `butler/llm.py`, `ChatStream` (has `owner` already) | Butler, Family page, Morning brief |
| wisp test pit scribe | `qwen/tools/llama.py` | Test pit scribe |
| toolbag side calls | `servers/llama_side.py` `_req()`, `moss_studio.py` | the tool's name, e.g. Office (looking at a page) |
| GPU leases | `holder` is sent already | `wisp-asr`, `toolbag-moss`, `toolbag-sam3`, `recon:*` get a readable name in the UI |

## 4. Limits to know about

- **wisp has its own queue.** `butler/modelgate.py` lets one wisp request through at a time, so wisp work waiting there is not visible to llama-server. The indicator shows the one that runs.
- **Gaps between tool calls.** A chat in a tool loop has an idle slot while a tool runs, so the chip can go out for a moment in the middle of someone's work. `last` softens this: the panel shows "Butler, 15 s ago".
- **No time estimate.** Most requests have no useful token limit, so "how much longer" is unknown. The plan shows elapsed time, and a percentage while a prompt is being read.
- **Router mode** is left out: the indicator stays hidden there. The home server does not use it.

## 5. Steps

1. **Server**: activity list, `/activity`, User-Agent label, lease field. Useful alone through curl.
2. **UI**: store, waiting text, chip and panel.
3. **Names**: the device name setting, then the headers in toolbag and wisp (two other folders, separate commits).

Steps 1 and 2 together already answer both questions of section 1. Step 3 turns "Python program" into "Butler".

## 6. Tests

- `tools/server/tests/unit/test_activity.py`, `-np 1` with the tiny model: a long request plus a second one gives one `writing` and one `waiting` with `ahead: 1`; the names; the User-Agent fallback; `mine` for the right id only; a waiting client that disconnects leaves the list; a finished one leaves it and becomes `last`; hydra gives one entry; a lease appears and goes away on release and on expiry; 401 without the key; no prompt text, client id or conversation id anywhere in the answer; a sleeping server stays asleep.
- UI unit tests for the texts and for the polling rules (hidden tab, 404), and a story for the chip and the panel.
- By hand: the phone and the laptop at once against the home server, with a butler turn between them.
- Cost: `llama-server` token rate with and without a tab polling, expected to be within noise.

## 7. Not in this plan

- **Priorities or cancelling someone else's request.** Worth a plan of its own once the indicator shows how often collisions happen and between whom.
- **wisp's gate assumes it has the slot to itself.** Read in the code, not tested: `ModelGate._swap_to()` does nothing when the owner is unchanged, so after a web UI chat used the slot in between, the butler does not restore its saved state and may have to read its prompt again; on an owner switch it would save the web chat's state under the old owner's name. Replies stay correct, they only start slower, and the server's prompt cache may hide it. `/activity` could tell the gate that somebody else was there.

## 8. Decisions

- **Names are shown to everyone** (Kyle, 2026-12-28): whoever has the API key sees the name of every program and every device that uses the server, and since when. Never what the request is about (section 3.2).

## 9. As built

- One more state, `listening`: a realtime voice session that holds a slot and waits for audio.
- The lease is not reported by hooks in grant, renew and release: `activity_publish()` copies it once per pass of the main loop, which covers expiry too.
- A request that was refused (bad parameters) does not become `last`.
- A router answers 501. The web UI takes 404 and 501 as "no list here" and stops asking until the page is reloaded.
- In plain chat the form's card rests on the row under it, so the card moves up while the chip is there (`rowExpanded` in `ChatForm.svelte`).
- `mine` needs `X-Client-Id`. A browser cannot put headers on a websocket, so a realtime voice session of this browser shows as somebody else's.
- The device name is on the first settings page. That page does not draw plain text fields, so the name has its own field list, like the API key.
- Agents are told to send the name in `AGENTS.md`, the fork's README and `tools/server/README.md`.
