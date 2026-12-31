/**
 * fork: lets llama-server go on with a tool loop while this page is away (a locked phone, a closed
 * tab). The page drives the loop as always. Each step and each tool call has an id, so when the page
 * comes back it asks for the same things again and gets what the server did meanwhile, or is doing.
 * See PLAN-work-while-locked.md.
 */

import { isAbortError } from './abort';
import { ApiError } from './api-fetch';
import { sendOnce, waitUntilReachable, wasAway } from './resumable-request';
import { uuid } from './uuid';
import {
	HEADERS,
	HTTP_STATUS,
	STREAM_RESUME_MAX_ATTEMPTS,
	STREAM_RESUME_RETRY_MS
} from '#lib/constants/index.ts';

/** What the server needs to know to go on alone, sent with each request of a run. */
export interface ServerRunSpec {
	/** Tools of llama-server's MCP servers that run without asking. */
	auto_mcp_tools: string[];
	/** llama-server's own tools that run without asking. */
	auto_tools: string[];
	/** The page compacts the conversation at this many tokens; -1 for never. */
	compact_at: number;
	audio: boolean;
	cwd?: string;
	keep_reasoning: boolean;
	steps_left: number;
	vision: boolean;
}

/** One request of a run. */
export interface ServerRunStep {
	requestId: string;
	spec: ServerRunSpec;
}

/** One tool loop: its id, and the number of its last request. */
export interface ServerRun {
	id: string;
	step: number;
}

const STEP_SEPARATOR = '.';
const STEP_ID_REGEX = /^(.+)\.(\d{1,6})$/;
// the run each conversation is in, so a tool call knows its own
const runs = new Map<string, ServerRun>();

export function parseStepId(requestId?: string): ServerRun | null {
	const match = requestId?.match(STEP_ID_REGEX);

	return match ? { id: match[1], step: Number(match[2]) } : null;
}

/**
 * Starts a run for the conversation, or takes up the one that `lastRequestId` belongs to.
 * @param isRejoin - `lastRequestId` is asked for again, instead of the step after it
 */
export function startServerRun(
	conversationId: string,
	lastRequestId?: string,
	isRejoin = false
): ServerRun {
	const last = parseStepId(lastRequestId);
	const run = last
		? { id: last.id, step: isRejoin ? last.step - 1 : last.step }
		: { id: uuid(), step: 0 };

	runs.set(conversationId, run);

	return run;
}

export function endServerRun(conversationId: string, run: ServerRun): void {
	if (runs.get(conversationId) === run) runs.delete(conversationId);
}

/** The request id of the run's next step. */
export function nextStepId(run: ServerRun): string {
	run.step++;

	return `${run.id}${STEP_SEPARATOR}${run.step}`;
}

/** A tool call whose result the server does not have, or never got to hear of. */
export class LostToolCallError extends Error {
	constructor(cause?: unknown) {
		super('the result of the tool call is lost', { cause });
		this.name = 'LostToolCallError';
	}
}

// fetch fails with a TypeError when the connection drops; apiFetch wraps it
const isConnectionError = (error: unknown) =>
	error instanceof TypeError || (error instanceof Error && error.cause instanceof TypeError);

// sendOnce let go of the request; apiFetch wraps that too, so the name is on the cause
const isLetGoError = (error: unknown) =>
	isAbortError(error) || (error instanceof Error && isAbortError(error.cause));

/**
 * Sends a tool call. In a run it is asked for again when the connection drops: the server runs it
 * once and keeps the result. Outside of one, `ask` is called once, as it would be without this.
 * @param wasSent - the call went out before, from a page that is gone
 */
export async function askTool<T>(
	{
		callId,
		conversationId,
		signal,
		wasSent = false
	}: { callId: string; conversationId: string; signal?: AbortSignal; wasSent?: boolean },
	ask: (headers: Record<string, string>, signal?: AbortSignal) => Promise<T>
): Promise<T> {
	const run = runs.get(conversationId);

	if (!run) return ask({}, signal);

	const headers = { [HEADERS.X_RUN_ID_HEADER]: run.id, [HEADERS.X_TOOL_CALL_ID_HEADER]: callId };

	let isRetry = wasSent;

	for (let attempt = 1; ; attempt++) {
		try {
			return await sendOnce(
				(inner) =>
					ask(isRetry ? { ...headers, [HEADERS.X_TOOL_RETRY_HEADER]: '1' } : headers, inner),
				signal
			);
		} catch (error) {
			signal?.throwIfAborted();

			// the server never got the call, or it restarted
			if (isRetry && error instanceof ApiError && error.status === HTTP_STATUS.NOT_FOUND) {
				throw new LostToolCallError(error);
			}

			// sendOnce lets go of a request that was silent while the page was hidden
			if (!isConnectionError(error) && !isLetGoError(error)) throw error;

			// a server that is down answers nobody
			if (attempt >= STREAM_RESUME_MAX_ATTEMPTS || (!wasSent && !wasAway())) {
				throw isRetry ? new LostToolCallError(error) : error;
			}
		}

		isRetry = true;
		await waitUntilReachable(signal);

		if (attempt > 1) {
			await new Promise((resolve) => setTimeout(resolve, (attempt - 1) * STREAM_RESUME_RETRY_MS));
		}

		signal?.throwIfAborted();
	}
}
