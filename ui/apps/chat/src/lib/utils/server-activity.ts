import { formatElapsedTime } from './formatters';
import {
	GPU_LEASE_HOLDER_NAMES,
	SERVER_ACTIVITY_YOU,
	SERVER_ACTIVITY_YOUR_OTHER_CHAT
} from '#lib/constants/index.ts';
import type { ServerActivity, ServerActivityRequest } from '#lib/types/index.ts';

const isServed = (request: ServerActivityRequest) => request.state !== 'waiting';

/** The name for people of the program that borrowed the GPU */
export function leaseHolderName(holder: string): string {
	return GPU_LEASE_HOLDER_NAMES.find(([start]) => holder.startsWith(start))?.[1] ?? holder;
}

/** What a request is doing: "writing", "reading 43%" */
export function describeActivityState({ prompt, state }: ServerActivityRequest): string {
	if (state !== 'reading' || prompt.total <= 0) return state;

	return `reading ${Math.min(100, Math.floor((prompt.done / prompt.total) * 100))}%`;
}

/** The line under a request's name in the list: "writing, 310 tokens, 42s" */
export function describeActivityRequest(request: ServerActivityRequest, sinceMs: number): string {
	return [
		describeActivityState(request),
		request.generated > 0 ? `${request.generated.toLocaleString()} tokens` : '',
		formatElapsedTime(request.age_ms + sinceMs)
	]
		.filter(Boolean)
		.join(', ');
}

export function activityRequestName({ client, mine }: ServerActivityRequest): string {
	return mine ? `${SERVER_ACTIVITY_YOU} (${client})` : client;
}

/**
 * Who keeps the server busy besides the chat on screen, for the chip: a name, and how many more
 * there are. Null when nobody does.
 * @param isOwnReplyRunning - the chat on screen waits for a reply, so one of my requests is its own
 */
export function activityChip(
	activity: ServerActivity | null,
	isOwnReplyRunning: boolean
): { name: string; others: number } | null {
	if (!activity) return null;

	const others = activity.requests.filter((request) => !request.mine);
	const otherChats = Math.max(
		0,
		activity.requests.length - others.length - (isOwnReplyRunning ? 1 : 0)
	);
	const names = [
		...(activity.lease ? [`${leaseHolderName(activity.lease.holder)} (GPU)`] : []),
		...others.filter(isServed).map(({ client }) => client),
		...others.filter((request) => !isServed(request)).map(({ client }) => client),
		...Array.from({ length: otherChats }, () => SERVER_ACTIVITY_YOUR_OTHER_CHAT)
	];

	return names.length > 0 ? { name: names[0], others: names.length - 1 } : null;
}

/**
 * What my newest request waits for: "Waiting for Butler (writing, 42s so far)". Null while none
 * of mine waits, or nobody is before it.
 * @param sinceMs - the age of the answer, added to the times in it
 */
export function activityWaitingText(
	activity: ServerActivity | null,
	sinceMs: number
): string | null {
	if (!activity) return null;

	const index = activity.requests.findLastIndex((request) => request.mine && !isServed(request));

	if (index < 0) return null;

	if (activity.lease) {
		return `Waiting: the GPU is lent to ${leaseHolderName(activity.lease.holder)}`;
	}

	const ahead = activity.requests.slice(0, index);
	const first = ahead.find(isServed) ?? ahead[0];

	if (!first) return null;

	const name = first.mine ? SERVER_ACTIVITY_YOUR_OTHER_CHAT : first.client;
	const doing = describeActivityState(first);

	return ahead.length === 1
		? `Waiting for ${name} (${doing}, ${formatElapsedTime(first.age_ms + sinceMs)} so far)`
		: `Waiting: ${ahead.length} requests ahead, ${name} is ${doing}`;
}
