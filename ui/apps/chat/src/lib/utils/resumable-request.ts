/**
 * fork: opens a streamed reply that outlives its connection. A phone that locks drops the request
 * while it waits for the first token; the server goes on with it, so the reply is found again by
 * its request id instead of being given up on. Only a request the server never got is sent again.
 */

import {
	STREAM_AWAY_GRACE_MS,
	STREAM_RESUME_MAX_ATTEMPTS,
	STREAM_RESUME_RETRY_MS,
	STREAM_VISIBILITY_KICK_MS
} from '#lib/constants/index.ts';
import { getAuthHeaders } from '#lib/utils/api-headers.ts';

const isAway = () =>
	typeof document !== 'undefined' &&
	(document.visibilityState !== 'visible' || navigator.onLine === false);

// when the page was last seen hidden or offline; a frozen page learns of it only as it wakes
let lastAwayAt = Number.NEGATIVE_INFINITY;

if (typeof document !== 'undefined') {
	const note = () => (lastAwayAt = Date.now());

	document.addEventListener('visibilitychange', note);
	window.addEventListener('offline', note);
	window.addEventListener('online', note);
}

/** Whether a failure now is the page's doing: it is, or just was, hidden or offline. */
export const wasAway = () => isAway() || Date.now() - lastAwayAt < STREAM_AWAY_GRACE_MS;

/**
 * Resolves once the page can reach the server again: in front and online. A hidden page is
 * throttled or frozen and an offline one cannot fetch, so a request made then only burns a try.
 */
export function waitUntilReachable(signal?: AbortSignal): Promise<void> {
	if (!isAway() || signal?.aborted) return Promise.resolve();

	return new Promise((resolve) => {
		function check() {
			if (isAway() && !signal?.aborted) return;

			document.removeEventListener('visibilitychange', check);
			window.removeEventListener('online', check);
			signal?.removeEventListener('abort', check);
			resolve();
		}

		document.addEventListener('visibilitychange', check);
		window.addEventListener('online', check);
		signal?.addEventListener('abort', check, { once: true });
	});
}

/** A GET whose status line must come within `ms`; the body may then take as long as it likes. */
export async function fetchHeadersWithin(
	url: string,
	ms: number,
	signal?: AbortSignal
): Promise<Response> {
	const inner = new AbortController();
	const relay = () => inner.abort(signal?.reason);

	if (signal?.aborted) relay();

	signal?.addEventListener('abort', relay, { once: true });
	const timer = setTimeout(() => inner.abort(), ms);

	try {
		return await fetch(url, { headers: getAuthHeaders(), signal: inner.signal });
	} finally {
		// the relay stays: a stop must still end the body
		clearTimeout(timer);
	}
}

/** Sends the request, but lets go of it when the page comes back from a lock with no answer yet. */
async function sendOnce(
	send: (signal?: AbortSignal) => Promise<Response>,
	signal?: AbortSignal
): Promise<Response> {
	if (typeof document === 'undefined') return send(signal);

	const inner = new AbortController();
	const relay = () => inner.abort(signal?.reason);

	if (signal?.aborted) relay();

	signal?.addEventListener('abort', relay, { once: true });

	let hiddenAt: number | undefined;

	const onVisibility = () => {
		if (document.visibilityState === 'hidden') {
			hiddenAt = Date.now();
		} else if (hiddenAt !== undefined && Date.now() - hiddenAt > STREAM_VISIBILITY_KICK_MS) {
			inner.abort();
		}
	};

	document.addEventListener('visibilitychange', onVisibility);

	try {
		return await send(inner.signal);
	} finally {
		document.removeEventListener('visibilitychange', onVisibility);
	}
}

export async function openResumable({
	findReply,
	isRejoin,
	send,
	signal
}: {
	/** The reply the server has for this request, 'none' when it has none, throws when unreachable. */
	findReply: () => Promise<Response | 'none'>;
	/** The request went out before, from a page that is gone: look for its reply first. */
	isRejoin: boolean;
	send: (signal?: AbortSignal) => Promise<Response>;
	signal?: AbortSignal;
}): Promise<Response> {
	let shouldSend = !isRejoin;

	for (let attempt = 1; ; attempt++) {
		let failure: unknown;

		try {
			if (shouldSend) return await sendOnce(send, signal);

			const reply = await findReply();

			signal?.throwIfAborted();

			if (reply !== 'none') return reply;

			return await sendOnce(send, signal);
		} catch (error) {
			signal?.throwIfAborted();
			failure = error;
		}

		// a server that is down answers nobody: say so at once, unless the page itself was away
		if (attempt >= STREAM_RESUME_MAX_ATTEMPTS || (!isRejoin && !wasAway())) throw failure;

		shouldSend = false;
		await waitUntilReachable(signal);

		if (attempt > 1) {
			await new Promise((resolve) => setTimeout(resolve, (attempt - 1) * STREAM_RESUME_RETRY_MS));
		}

		signal?.throwIfAborted();
	}
}
