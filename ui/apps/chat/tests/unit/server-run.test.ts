import { beforeEach, describe, expect, it, vi } from 'vitest';

// node env unit project has no DOM: a page whose visibility the tests set, there before the import
const page = vi.hoisted(() => {
	const listeners = new Set<() => void>();
	const target = {
		addEventListener: (_: string, fn: () => void) => listeners.add(fn),
		removeEventListener: (_: string, fn: () => void) => listeners.delete(fn),
		visibilityState: 'visible'
	};

	vi.stubGlobal('document', target);
	vi.stubGlobal('window', target);

	return {
		show(state: 'hidden' | 'visible') {
			target.visibilityState = state;

			for (const fn of [...listeners]) fn();
		}
	};
});

vi.mock('#lib/utils/api-headers.ts', () => ({ getAuthHeaders: () => ({}) }));

import { ApiError } from '#lib/utils/api-fetch.ts';
import {
	askTool,
	endServerRun,
	LostToolCallError,
	nextStepId,
	parseStepId,
	startServerRun
} from '#lib/utils/server-run.ts';

const CONV = 'conv';
const lost = () =>
	Promise.reject(new Error('no connection', { cause: new TypeError('Load failed') }));

describe('step ids', () => {
	it('counts the steps of a new run', () => {
		const run = startServerRun(CONV);

		expect(nextStepId(run)).toBe(`${run.id}.1`);
		expect(nextStepId(run)).toBe(`${run.id}.2`);
		expect(parseStepId(`${run.id}.2`)).toEqual({ id: run.id, step: 2 });
	});

	it('goes on after the last step, or asks for it again', () => {
		expect(nextStepId(startServerRun(CONV, 'run.3'))).toBe('run.4');
		expect(nextStepId(startServerRun(CONV, 'run.3', true))).toBe('run.3');
	});

	it('starts a new run after a request that was no step', () => {
		const run = startServerRun(CONV, '0b1c2d3e-aaaa-bbbb-cccc-000000000000', true);

		expect(run.step).toBe(0);
		expect(parseStepId('0b1c2d3e')).toBeNull();
		expect(parseStepId(undefined)).toBeNull();
	});
});

describe('askTool', () => {
	const call = { callId: 'c1', conversationId: CONV };

	beforeEach(() => {
		vi.useFakeTimers({ now: Date.now() + 3_600_000 });
		page.show('visible');
		vi.advanceTimersByTime(3_600_000);
		startServerRun(CONV, 'run.1');
	});

	it('names the call and its run', async () => {
		const ask = vi.fn().mockResolvedValue('result');

		await expect(askTool(call, ask)).resolves.toBe('result');
		expect(ask.mock.calls[0][0]).toEqual({ 'X-Run-Id': 'run', 'X-Tool-Call-Id': 'c1' });
	});

	it('sends nothing extra outside of a run, and asks once', async () => {
		const run = startServerRun(CONV);

		endServerRun(CONV, run);
		const ask = vi.fn(lost);

		page.show('hidden');
		await expect(askTool(call, ask)).rejects.toThrow('no connection');
		expect(ask).toHaveBeenCalledTimes(1);
		expect(ask.mock.calls[0]).toEqual([{}, undefined]);
	});

	it('asks for the result once the phone is unlocked', async () => {
		const ask = vi.fn(lost);

		page.show('hidden');
		const result = askTool(call, ask);

		await vi.advanceTimersByTimeAsync(600_000);
		expect(ask).toHaveBeenCalledTimes(1);

		ask.mockResolvedValue('result' as never);
		page.show('visible');
		await expect(result).resolves.toBe('result');
		expect(ask).toHaveBeenCalledTimes(2);
		expect(ask.mock.calls[1][0 as never]).toEqual({
			'X-Run-Id': 'run',
			'X-Tool-Call-Id': 'c1',
			'X-Tool-Retry': '1'
		});
	});

	it('lets go of a call that stays silent after the phone was locked', async () => {
		const ask = vi.fn(
			(_: Record<string, string>, signal?: AbortSignal) =>
				new Promise<string>((_resolve, reject) => {
					signal?.addEventListener('abort', () => reject(new DOMException('', 'AbortError')));
				})
		);
		const result = askTool(call, ask);

		page.show('hidden');
		await vi.advanceTimersByTimeAsync(60_000);
		ask.mockResolvedValue('result');
		page.show('visible');
		await expect(result).resolves.toBe('result');
	});

	it('asks again when apiFetch hands on the let-go request as a network error', async () => {
		const ask = vi.fn(
			(_: Record<string, string>, signal?: AbortSignal) =>
				new Promise<string>((_resolve, reject) => {
					signal?.addEventListener('abort', () =>
						reject(
							new Error('Failed to connect to server (The operation was aborted. )', {
								cause: new DOMException('The operation was aborted. ', 'AbortError')
							})
						)
					);
				})
		);
		const result = askTool(call, ask);

		page.show('hidden');
		await vi.advanceTimersByTimeAsync(60_000);
		ask.mockResolvedValue('result');
		page.show('visible');
		await expect(result).resolves.toBe('result');
		expect(ask).toHaveBeenCalledTimes(2);
	});

	it('says that a result is lost when the server does not know the call', async () => {
		const ask = vi.fn().mockRejectedValue(new ApiError('unknown run', 404));

		await expect(askTool({ ...call, wasSent: true }, ask)).rejects.toBeInstanceOf(
			LostToolCallError
		);
		expect(ask).toHaveBeenCalledTimes(1);
	});

	it('passes on an error of the server, and a connection lost with the page in front', async () => {
		await expect(
			askTool(call, () => Promise.reject(new ApiError('no such tool', 404)))
		).rejects.toBeInstanceOf(ApiError);

		const ask = vi.fn(lost);

		await expect(askTool(call, ask)).rejects.toThrow('no connection');
		expect(ask).toHaveBeenCalledTimes(1);
	});

	it('stops when the user does', async () => {
		const stop = new AbortController();
		const ask = vi.fn(lost);

		page.show('hidden');
		const result = askTool({ ...call, signal: stop.signal }, ask);

		await vi.advanceTimersByTimeAsync(10);
		stop.abort();
		await expect(result).rejects.toThrow();
		page.show('visible');
		expect(ask).toHaveBeenCalledTimes(1);
	});
});
