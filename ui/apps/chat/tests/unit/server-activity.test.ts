import { SETTINGS_KEYS } from '#lib/constants/index.ts';
import { ServerActivityService } from '#lib/services/server-activity.service.ts';
import { serverActivityStore } from '#lib/stores/server-activity.svelte.ts';
import { settingsStore } from '#lib/stores/settings/index.svelte.ts';
import type { ServerActivity, ServerActivityRequest } from '#lib/types/index.ts';
import { ApiError } from '#lib/utils/api-fetch.ts';
import { getClientHeaders } from '#lib/utils/client-headers.ts';
import {
	activityChip,
	activityWaitingText,
	describeActivityRequest,
	leaseHolderName
} from '#lib/utils/server-activity.ts';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

let nextId = 1;

const request = (overrides: Partial<ServerActivityRequest>): ServerActivityRequest => ({
	age_ms: 0,
	client: 'Butler',
	generated: 0,
	id: nextId++,
	kind: 'chat',
	max: null,
	mine: false,
	prompt: { done: 100, total: 100 },
	state: 'writing',
	...overrides
});
const activity = (
	requests: ServerActivityRequest[],
	holder: string | null = null
): ServerActivity => ({
	busy: requests.length > 0 || holder !== null,
	last: null,
	lease: holder === null ? null : { expires_in_ms: 1000, held_ms: 500, holder },
	requests,
	slots: 1
});
const mine = (overrides: Partial<ServerActivityRequest> = {}) =>
	request({ client: 'Laptop', mine: true, ...overrides });

describe('activityWaitingText', () => {
	it('names the one request ahead, with a time that goes on', () => {
		const list = activity([request({ age_ms: 40_000 }), mine({ state: 'waiting' })]);

		expect(activityWaitingText(list, 2000)).toBe('Waiting for Butler (writing, 42s so far)');
	});

	it('counts several and names the one being served', () => {
		const list = activity([
			request({ client: 'Tablet', state: 'waiting' }),
			request({ client: 'Scribe', prompt: { done: 43, total: 100 }, state: 'reading' }),
			mine({ state: 'waiting' })
		]);

		expect(activityWaitingText(list, 0)).toBe('Waiting: 2 requests ahead, Scribe is reading 43%');
	});

	it('names the program that borrowed the GPU', () => {
		const list = activity([mine({ state: 'waiting' })], 'wisp-asr');

		expect(activityWaitingText(list, 0)).toBe('Waiting: the GPU is lent to Moonshine');
	});

	it('is null when none of mine waits, or nobody is ahead', () => {
		expect(activityWaitingText(null, 0)).toBeNull();
		expect(activityWaitingText(activity([]), 0)).toBeNull();
		expect(activityWaitingText(activity([mine(), request({ state: 'waiting' })]), 0)).toBeNull();
		expect(activityWaitingText(activity([mine({ state: 'waiting' }), request({})]), 0)).toBeNull();
	});

	it('does not call my other chat by the name of this device', () => {
		const list = activity([mine(), mine({ state: 'waiting' })]);

		expect(activityWaitingText(list, 0)).toBe('Waiting for your other chat (writing, 0s so far)');
	});
});

describe('activityChip', () => {
	it('is not there for an idle server or the chat on screen', () => {
		expect(activityChip(null, false)).toBeNull();
		expect(activityChip(activity([]), false)).toBeNull();
		expect(activityChip(activity([mine()]), true)).toBeNull();
	});

	it('names who is served before who waits', () => {
		const list = activity([request({ client: 'Tablet', state: 'waiting' }), request({}), mine()]);

		expect(activityChip(list, true)).toEqual({ name: 'Butler', others: 1 });
	});

	it('knows my other chat', () => {
		expect(activityChip(activity([mine()]), false)).toEqual({ name: 'your other chat', others: 0 });
		expect(activityChip(activity([mine(), mine()]), true)).toEqual({
			name: 'your other chat',
			others: 0
		});
	});

	it('names a GPU lease first', () => {
		expect(activityChip(activity([request({ state: 'paused' })], 'recon:mvs'), false)).toEqual({
			name: 'COLMAP (GPU)',
			others: 1
		});
	});
});

describe('texts', () => {
	it('describes a request in one line', () => {
		expect(describeActivityRequest(request({ age_ms: 41_000, generated: 310 }), 1000)).toBe(
			'writing, 310 tokens, 42s'
		);
		expect(
			describeActivityRequest(request({ prompt: { done: 0, total: 0 }, state: 'reading' }), 0)
		).toBe('reading, 0s');
	});

	it('keeps the name of a holder it does not know', () => {
		expect(leaseHolderName('blender')).toBe('blender');
	});
});

describe('getClientHeaders', () => {
	afterEach(() => settingsStore.updateConfig(SETTINGS_KEYS.CLIENT_NAME, ''));

	it('sends one id, and a name only when there is one', () => {
		const headers = getClientHeaders();

		expect(headers['X-Client-Id']).toBeTruthy();
		expect(getClientHeaders()['X-Client-Id']).toBe(headers['X-Client-Id']);
		expect(headers['X-Client-Name']).toBeUndefined();
	});

	it('encodes a name that a header can not hold', () => {
		settingsStore.updateConfig(SETTINGS_KEYS.CLIENT_NAME, ' K\u00fcche ');
		expect(getClientHeaders()['X-Client-Name']).toBe('K%C3%BCche');

		// half an emoji
		settingsStore.updateConfig(SETTINGS_KEYS.CLIENT_NAME, '\ud83d');
		expect(getClientHeaders()['X-Client-Name']).toBeUndefined();
	});
});

// last: an answer of 404 switches the store off for good
describe('serverActivityStore', () => {
	beforeEach(() => void vi.useFakeTimers());

	afterEach(() => {
		vi.restoreAllMocks();
		vi.useRealTimers();
	});

	it('asks often while busy, seldom while idle, and not at all when nobody watches', async () => {
		const fetch = vi.spyOn(ServerActivityService, 'fetch').mockResolvedValue(activity([]));
		const unwatch = serverActivityStore.watch();

		await vi.advanceTimersByTimeAsync(0);
		expect(fetch).toHaveBeenCalledTimes(1);
		await vi.advanceTimersByTimeAsync(9900);
		expect(fetch).toHaveBeenCalledTimes(1);

		fetch.mockResolvedValue(activity([request({})]));
		await vi.advanceTimersByTimeAsync(200);
		expect(fetch).toHaveBeenCalledTimes(2);
		expect(serverActivityStore.chip).toEqual({ name: 'Butler', others: 0 });
		await vi.advanceTimersByTimeAsync(2000);
		expect(fetch).toHaveBeenCalledTimes(3);

		unwatch();
		expect(serverActivityStore.chip).toBeNull();
		await vi.advanceTimersByTimeAsync(60_000);
		expect(fetch).toHaveBeenCalledTimes(3);
	});

	it('asks soon after my reply starts, and says what it waits for', async () => {
		const fetch = vi.spyOn(ServerActivityService, 'fetch').mockResolvedValue(activity([]));
		const unwatch = serverActivityStore.watch();

		await vi.advanceTimersByTimeAsync(0);
		fetch.mockResolvedValue(activity([request({}), mine({ state: 'waiting' })]));
		serverActivityStore.setOwnReplyRunning(true);
		await vi.advanceTimersByTimeAsync(400);
		expect(serverActivityStore.waitingText).toBe('Waiting for Butler (writing, 0s so far)');

		// the time goes on between two answers
		await vi.advanceTimersByTimeAsync(1700);
		expect(fetch).toHaveBeenCalledTimes(2);
		expect(serverActivityStore.waitingText).toBe('Waiting for Butler (writing, 1s so far)');

		serverActivityStore.setOwnReplyRunning(false);
		expect(serverActivityStore.waitingText).toBeNull();
		unwatch();
	});

	it('forgets the list when the server stops answering, and asks again', async () => {
		const fetch = vi
			.spyOn(ServerActivityService, 'fetch')
			.mockResolvedValue(activity([request({})]));
		const unwatch = serverActivityStore.watch();

		await vi.advanceTimersByTimeAsync(0);
		expect(serverActivityStore.chip).not.toBeNull();
		fetch.mockRejectedValue(new Error('gone'));
		await vi.advanceTimersByTimeAsync(2000);
		expect(serverActivityStore.chip).toBeNull();
		fetch.mockResolvedValue(activity([request({})]));
		await vi.advanceTimersByTimeAsync(10_000);
		expect(serverActivityStore.chip).not.toBeNull();
		unwatch();
	});

	it('stops for good on a server without the list', async () => {
		const fetch = vi
			.spyOn(ServerActivityService, 'fetch')
			.mockRejectedValue(new ApiError('not found', 404));
		const unwatch = serverActivityStore.watch();

		await vi.advanceTimersByTimeAsync(60_000);
		serverActivityStore.setOwnReplyRunning(true);
		await vi.advanceTimersByTimeAsync(60_000);
		expect(fetch).toHaveBeenCalledTimes(1);
		unwatch();
	});
});
