# PLAN - keep working while the phone is locked

Status: built 2026-12-28 on branch `work-while-locked`, checked with the real 35B and a phone-sized Chrome whose connection was cut, not yet with the iPhone. Section 9 says what differs from the design. Planned against `master` at `c34c48d8f`.

## 1. The problem

A family member uses the web UI on an iPhone. When the screen goes off, a task that needs several steps stops until the phone is unlocked. The fix of 2026-12-23 (`d9c62e019`) made sure that nothing is lost; it did not make the work go on.

One task is a loop: Qwen answers with a tool call, the tool runs, its result goes back to Qwen, and so on. That loop runs in the page (`ui/lib/harness`, driven by `stores/agentic`). iOS freezes the page when the screen goes off, so:

| when the screen goes off | today |
|---|---|
| Qwen is writing | the server finishes that step and keeps it 12 h (`server-stream.cpp`). Then nothing happens |
| a tool is running | the connection drops, the server cancels an MCP tool (`server_mcp_transport::send_rpc`), and Qwen is later told that the result is unknown |
| between two steps | nothing happens until the page wakes |

A plain question without tools already works with the screen off.

No trick in the page can fix this. iOS gives a frozen page no script, no fetch and no background sync. So somebody else has to run the loop, and the server already has everything it takes: the model, the server tools and the MCP tools (`--tools`, `--mcp-servers-config`).

## 2. The idea: the server works ahead, the page catches up

The page stays in charge as it is now. The server gets one new habit: when a step ends with tool calls and the page does not come for the next one within a few seconds, the server does the next step itself, and keeps the result under the id the page will ask for.

```
page awake     step 1 ------ tool ------ step 2 ...            (as today, the server only watches)
screen off     step 1 ------ [5 s] -- tool ------ step 2 -- tool -- step 3, done     (server)
page wakes     asks for the tool result of step 1  -> it is there already
               asks for step 2                     -> it is there already, replayed at once
               ... until it reaches the point where the server is, and goes on from there
```

It works because every step gets an id that both sides can work out:

- **A run** has a random id, made by the page: `R`.
- **Step n** has the request id `R.n` (the existing `X-Stream-Request-Id`).
- **A tool call** has the id the model gave it.

And because asking twice becomes harmless: a second request with an id the server knows does not run again, it gets the stored or still running answer. So there is no handover to get wrong. The server never has to know if the phone is really asleep, which it often can not see, since nginx keeps the connection open. If both come at the same moment, the first one runs the step and the other one reads along.

The conversation itself stays in the browser's database, as today. The page writes every message while it catches up, by its normal code. Nothing new has to be merged.

### Why not the other ways

| way | why not |
|---|---|
| the server always runs the loop | the page's loop also has approvals, compaction, hats, hydra, messages sent in between and browser tools. All of it would have to move |
| a second program (Node or Python) that runs the loop | one more service to start, watch and update, and it needs the same handover |
| keep the screen on while Qwen works | easy, but it is the opposite of the wish, and costs battery |
| play silent audio to keep the page alive | a hack that depends on the iOS version |

## 3. Server

New fork-owned files `server-run.{h,cpp}`; hooks of one or two lines elsewhere (FORK-SYNC.md, rule 1).

### 3.1 What the page sends along

One extra field in the chat request, `run`, which only this fork reads:

```json
"run": {
  "id": "R", "step": 1,
  "auto_tools": ["web_search", "web_fetch", "read_pdf"],
  "steps_left": 24,
  "cwd": null
}
```

`auto_tools` are the tools that would run without asking in this chat at this moment (`permissionsStore.runsWithoutAsking`) **and** that the server can run itself (server tools and its MCP tools). The server never runs any other tool ahead.

### 3.2 The run manager

- **Step store.** Finished and running steps by request id, not only the newest one of a conversation. Today `create_or_replace` keeps one stream per conversation, so step 2 would throw step 1 away before the page has read it. The existing limits stay: 12 h, 64 MB for everything finished.
- **Tool store.** Results by run id and tool call id. A tool call that belongs to a run is no longer cancelled when its connection drops, only by Stop.
- **Working ahead.** When a step of a run ends with tool calls, a timer starts (5 s). A request of the page for one of the calls or for the next step stops it. If it fires: run the calls in order, build the next request, run it, and so on.
- **The next request** is the last one plus the assistant message and the tool results, in the shape the page uses. Three things need care, because a difference costs a full re-read of the prompt later: the split at loop guard notes (`splitAtLoopGuardNotes`), a prefill that only the first step has, and the settings that go along unchanged.
- **It calls the normal handlers** (`routes.post_chat_completions`, `server_tools::handle_post`) with a request built in memory, as `register_gcp_compat` already does. So slots, prompt cache, loop guard and `/activity` work as always; the run shows under the device's name.
- **One thread per run**, only while it works ahead.

### 3.3 When the server stops and waits for the page

- the answer has no tool call: done
- a tool that is not in `auto_tools` (it needs an approval, or runs in the browser)
- the context is full: the page does the compaction
- `steps_left` is used up, or the run has worked alone for 2 hours
- Stop: `DELETE /v1/stream` ends the whole run, also a tool that is running

Whatever was done until then is kept, and the page goes on from there when it wakes.

## 4. Web UI

- Send `run` with the requests of the tool loop, and `R.n` as request id.
- Send the run id and the call id with each `POST /tools`. When the connection dropped during a tool, ask again with the same id instead of telling Qwen that the result is unknown (`withLostResult` stays for a server that forgot the run).
- Read a dropped stream by request id, not only by conversation (`findReply`, the resume in `handleStreamResponse`, `rejoinReply`).
- Attachment names come from the tool call id instead of the clock, so both sides write the same text.
- While it catches up the page shows the steps as they are read. No new screen is needed.

A server without the feature ignores the fields, and everything works as today.

## 5. What changes for the user

- Lock the phone, come back later: the task is further along or finished.
- It also holds when Safari throws the page away, when the tab is closed, or when a laptop's lid is closed. Opening the chat again shows the result; the record lasts 12 h.
- **Only tools set to "always allow" go on by themselves.** In the default mode every other tool asks first, and the question waits for the unlock. For the family phone that means: allow the web tools once with "always allow".
- The others who share the server see the run in the busy chip.
- Opening the chat is still needed to see the answer, there is no notification (section 7).

## 6. Steps and tests

1. **Server: ids.** Step store, tool store, asking twice is harmless. Tests: the same request id twice gives one generation and the same bytes; a tool call whose client leaves finishes, and its result is there for the second ask; Stop ends both.
2. **UI: ids.** Tests with the fake backend of the phone scenarios: connection cut while writing, during a tool, between steps, and a page that was reloaded. After this step a tool result is no longer lost. That is useful alone.
3. **Server: working ahead.** Tests: the client leaves after step 1 and the run ends by itself; a tool that is not allowed stops it; a page that comes back in the middle reads along; both at the same moment run a tool once (a tool that counts its calls); the 2 h and step limits; the prompt of the page's next request is a cache hit.
4. **By hand** with the real model and the iPhone: a web research task, locked for some minutes at different moments. Compare the chat with a run on the laptop.

Upstream files touched in the UI are the busy ones (`chat.service.ts`, `stores/agentic`, `stores/chat`), so the hooks stay short and the logic goes into `reply-run.ts` and `resumable-request.ts`, which are the fork's own.

## 7. Later, if wanted

- **A notification when Qwen is done or needs an approval.** iOS sends web notifications only to a page that was added to the Home Screen, through Apple's push service, so the server would have to talk to Apple. Reports on how reliable it is are mixed.
- **Compaction** on the server.

## 8. Decisions (Kyle, 2026-12-28)

- A tool that needs an approval waits until the phone is unlocked.
- A picture in a tool result does not stop the run.

## 9. As built

- **Pictures** go to the model as the tool gave them. The page would shrink one of more than 4 megapixels and turn a photo by its EXIF data; the server does neither. So the page marks such a picture (`asIs`) and leaves it alone later too, or the prompt cache would not fit any more. A sideways photo stays sideways for the model.
- **Tools of MCP servers** get only their arguments, no folder and no conversation id, as from the page. Strict tools refuse arguments they do not know.
- The page knows from `/props` (`runs`) that the server can do this. Without it everything works as before.
- A stream keeps 16 MiB instead of 4: with the timings on each token, 4 MiB was about 8k tokens, and the start of a longer reply was lost to a phone that came back.
- **Broken arguments** of a tool call (cut off, or not a JSON object): the tool does not run, the model reads an error, and the call goes back as `{}`. The page (`incomplete-tool-calls.ts`) and the server do the same.
- Not in a run: a message that is continued with the Continue button, and the first of the two requests of a thinking and response prefill.
- `test-server-run` also ran under GCC's thread sanitizer without a report.
- Measured: after a run of five steps that the server did alone, with a picture, the page caught up in 0.1 to 2.4 s, and the next message read 20 tokens. So the requests that the server builds are the same as the page's.
