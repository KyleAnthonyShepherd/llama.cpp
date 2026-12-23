/**
 * fork: what a page was doing for a conversation, kept in localStorage. The tool loop runs in the
 * page, so when a phone drops a locked page (or the user reloads it) this is how the next page
 * takes the run up again. A web lock tells a page that is gone from one still open in another tab.
 */

import { REPLY_RUN_LOCALSTORAGE_KEY_PREFIX } from '#lib/constants/index.ts';

export interface ReplyRun {
	/** The run is the agentic loop: its tool calls go on after the reply. */
	agentic: boolean;
	/** Tool calls of the current turn whose result is stored. */
	doneTools: string[];
	/** The run ended with an error the user saw: only a reply the server has is taken up again. */
	failed?: boolean;
	/** First assistant message of the current turn. */
	messageId: string;
	model?: string | null;
	/** The request of the current turn, see X-Stream-Request-Id. */
	requestId: string;
	/** Tool calls of the current turn that were sent. */
	startedTools: string[];
	updatedAt: number;
}

const keyOf = (convId: string) => REPLY_RUN_LOCALSTORAGE_KEY_PREFIX + convId;

export function getReplyRun(convId: string): ReplyRun | null {
	try {
		const run = JSON.parse(localStorage.getItem(keyOf(convId)) ?? 'null') as ReplyRun | null;

		return run && typeof run.messageId === 'string' ? run : null;
	} catch {
		return null;
	}
}

export function saveReplyRun(convId: string, run: Omit<ReplyRun, 'updatedAt'>): void {
	try {
		localStorage.setItem(keyOf(convId), JSON.stringify({ ...run, updatedAt: Date.now() }));
	} catch {
		// localStorage may be full or disabled: the run is then not taken up again
	}
}

export function updateReplyRun(convId: string, change: (run: ReplyRun) => Partial<ReplyRun>): void {
	const run = getReplyRun(convId);

	if (run) saveReplyRun(convId, { ...run, ...change(run) });
}

export function clearReplyRun(convId: string): void {
	try {
		localStorage.removeItem(keyOf(convId));
	} catch {
		// nothing to do
	}
}

/** Without web locks (plain http) a second tab cannot be told from a reload, so no run is taken up. */
export const canTakeUpRuns = () => typeof navigator !== 'undefined' && !!navigator.locks;

/** Runs `task` with the conversation's lock. `isFree` is false while another run holds it. */
export async function withReplyLock<T>(
	convId: string,
	task: (isFree: boolean) => Promise<T>
): Promise<T> {
	if (!canTakeUpRuns()) return task(false);

	return navigator.locks.request(keyOf(convId), { ifAvailable: true }, (lock) => task(!!lock));
}
