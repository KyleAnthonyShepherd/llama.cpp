// grace window after a visibilitychange before we kick a reader whose socket likely died
// while the tab was hidden. covers brief background pauses without thrashing live streams
export const STREAM_VISIBILITY_KICK_MS = 3000;

// fork: the server pings a stream every second, so one this quiet while the page is in front lost its socket
export const STREAM_SILENCE_KICK_MS = 20_000;

// fork: how long a resume waits for its status line, a socket from before a screen lock may never answer
export const STREAM_RESUME_TIMEOUT_MS = 15_000;

// fork: a request that fails this soon after the page was hidden or offline failed because of it
export const STREAM_AWAY_GRACE_MS = 30_000;

// fork: a run older than this is not taken up again on its own
export const REPLY_RUN_MAX_AGE_MS = 12 * 60 * 60 * 1000;

// fork: a request the server never got is sent again after a reload only while it is this fresh
export const REPLY_RUN_RESEND_MAX_AGE_MS = 10 * 60 * 1000;

// separator joining a conversation id and its per-model stream identity
// suffix (conv::model) used by the server side replay buffer
export const CONVERSATION_ID_SEPARATOR = '::';

/**
 * Server-sent events wire format, shared by the chat stream and the
 * /models/sse status feed (text/event-stream).
 */

// blank line between two events
export const SSE_RECORD_SEPARATOR = '\n\n';

// line break inside an event
export const SSE_LINE_SEPARATOR = '\n';

// data field prefix and end-of-stream marker, owned by the harness's client
export { SSE_DATA_PREFIX, SSE_DONE_MARKER } from '@ggml-org/llama-harness';
