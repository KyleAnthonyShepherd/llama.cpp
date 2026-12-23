import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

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

import { openResumable } from '#lib/utils/resumable-request.ts';

const reply = new Response('reply');
const lost = () => Promise.reject(new TypeError('Load failed'));

describe('openResumable', () => {
	beforeEach(() => {
		vi.useFakeTimers({ now: Date.now() + 3_600_000 });
	});
	afterEach(() => {
		page.show('visible');
		vi.useRealTimers();
	});

	it('says at once that the server is down while the page is in front', async () => {
		const findReply = vi.fn(async () => reply);

		await expect(openResumable({ findReply, isRejoin: false, send: lost })).rejects.toThrow(
			'Load failed'
		);
		expect(findReply).not.toHaveBeenCalled();
	});

	it('finds the reply of a request that a lock cut off, and does not send it twice', async () => {
		const send = vi.fn(() => {
			page.show('hidden');

			return lost();
		});
		const findReply = vi.fn(async () => reply);
		const opened = openResumable({ findReply, isRejoin: false, send });

		await vi.advanceTimersByTimeAsync(5000);
		expect(findReply).not.toHaveBeenCalled();

		page.show('visible');
		expect(await opened).toBe(reply);
		expect(send).toHaveBeenCalledTimes(1);
	});

	it('sends again a request the server never got', async () => {
		const send = vi.fn<() => Promise<Response>>(async () => reply);

		send.mockImplementationOnce(() => {
			page.show('hidden');

			return lost();
		});
		const opened = openResumable({ findReply: async () => 'none', isRejoin: false, send });

		await vi.advanceTimersByTimeAsync(10);
		page.show('visible');
		expect(await opened).toBe(reply);
		expect(send).toHaveBeenCalledTimes(2);
	});

	it('looks for the reply first when it takes up the request of a page that is gone', async () => {
		const send = vi.fn(async () => reply);

		expect(await openResumable({ findReply: async () => reply, isRejoin: true, send })).toBe(reply);
		expect(send).not.toHaveBeenCalled();
	});

	it('does not go on after a stop', async () => {
		const stop = new AbortController();
		const send = vi.fn(() => {
			page.show('hidden');

			return lost();
		});
		const opened = openResumable({
			findReply: async () => reply,
			isRejoin: false,
			send,
			signal: stop.signal
		});
		const settled = expect(opened).rejects.toThrow();

		await vi.advanceTimersByTimeAsync(10);
		stop.abort();
		await settled;
	});
});
