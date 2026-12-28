/**
 * serverActivityStore - Who uses the server now, besides the chat on screen
 *
 * The server answers one request at a time and shares itself with other people and programs. This
 * store reads its list of open requests while a chat form is on screen, so the form can say that
 * the server is busy before a message is sent, and a reply can say what it waits for. It polls:
 * an event stream would hold a server thread and one of the browser's few connections per tab.
 */

import {
	HTTP_STATUS,
	MS_PER_SECOND,
	SERVER_ACTIVITY_BUSY_POLL_MS,
	SERVER_ACTIVITY_IDLE_POLL_MS,
	SERVER_ACTIVITY_START_POLL_MS
} from '#lib/constants/index.ts';
import { ServerActivityService } from '#lib/services/server-activity.service.ts';
import type { ServerActivity } from '#lib/types/index.ts';
import { ApiError } from '#lib/utils/api-fetch.ts';
import { activityChip, activityWaitingText } from '#lib/utils/server-activity.ts';

/** The server has no such list: an upstream server, or a router */
const NO_LIST_STATUSES: readonly number[] = [HTTP_STATUS.NOT_FOUND, HTTP_STATUS.NOT_IMPLEMENTED];

class ServerActivityStore {
	/** The last answer, null while the server is not asked or does not say */
	activity = $state.raw<ServerActivity | null>(null);

	private abort: AbortController | null = null;
	private isOwnReplyRunning = $state(false);
	private isUnsupported = false;
	private now = $state(0);
	private receivedAt = $state(0);
	private ticker: ReturnType<typeof setInterval> | undefined;
	private timer: ReturnType<typeof setTimeout> | undefined;
	// a message edited in place has a chat form of its own
	private watchers = 0;

	/** Who to name in the chip, null when nobody else uses the server */
	get chip(): { name: string; others: number } | null {
		return activityChip(this.activity, this.isOwnReplyRunning);
	}

	/** The age of the last answer; the times in it go on meanwhile */
	get sinceMs(): number {
		return Math.max(0, this.now - this.receivedAt);
	}

	/** What the reply on screen waits for, null when it does not wait for another request */
	get waitingText(): string | null {
		return this.isOwnReplyRunning ? activityWaitingText(this.activity, this.sinceMs) : null;
	}

	/** The chat on screen starts or ends a reply: the list has just changed */
	setOwnReplyRunning(isRunning: boolean): void {
		if (isRunning === this.isOwnReplyRunning) return;

		this.isOwnReplyRunning = isRunning;

		if (this.watchers > 0) this.schedule(isRunning ? SERVER_ACTIVITY_START_POLL_MS : 0);
	}

	/** Reads the list until the returned function is called; hand it to an `$effect` */
	watch(): () => void {
		if (this.watchers++ === 0) this.start();

		return () => {
			if (--this.watchers === 0) this.stop();
		};
	}

	private async read(): Promise<void> {
		const abort = new AbortController();

		this.abort?.abort();
		this.abort = abort;

		try {
			const activity = await ServerActivityService.fetch(abort.signal);

			if (abort.signal.aborted) return;

			this.activity = activity;
			this.now = this.receivedAt = Date.now();
		} catch (error) {
			if (abort.signal.aborted) return;

			// an old answer would name somebody who may be long gone
			this.activity = null;

			if (error instanceof ApiError && NO_LIST_STATUSES.includes(error.status)) {
				this.isUnsupported = true;
				this.stop();

				return;
			}
		}

		this.schedule(
			this.activity?.busy || this.isOwnReplyRunning
				? SERVER_ACTIVITY_BUSY_POLL_MS
				: SERVER_ACTIVITY_IDLE_POLL_MS
		);
	}

	private schedule(delayMs: number): void {
		if (this.isUnsupported) return;

		clearTimeout(this.timer);
		this.timer = setTimeout(() => void this.read(), delayMs);
	}

	private start(): void {
		if (this.isUnsupported) return;

		this.schedule(0);
		this.ticker = setInterval(() => {
			if (this.activity?.busy) this.now = Date.now();
		}, MS_PER_SECOND);
	}

	private stop(): void {
		clearTimeout(this.timer);
		clearInterval(this.ticker);
		this.abort?.abort();
		this.activity = null;
	}
}

export const serverActivityStore = new ServerActivityStore();
