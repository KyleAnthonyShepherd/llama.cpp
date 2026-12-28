<script lang="ts">
	// Every request the server works on or keeps waiting, and the program that borrowed its GPU
	import { SERVER_ACTIVITY_NOTE, SERVER_ACTIVITY_TITLE } from '#lib/constants/index.ts';
	import type { ServerActivity } from '#lib/types/index.ts';
	import {
		activityRequestName,
		describeActivityRequest,
		formatElapsedTime,
		leaseHolderName
	} from '#lib/utils/index.ts';

	interface Props {
		activity: ServerActivity;
		/** the age of `activity`, added to the times in it */
		sinceMs?: number;
	}

	let { activity, sinceMs = 0 }: Props = $props();
</script>

{#snippet row(name: string, note: string)}
	<li class="min-w-0">
		<span class="block truncate text-body-sm">{name}</span>

		<span class="block truncate text-caption text-muted-foreground tabular-nums">{note}</span>
	</li>
{/snippet}

<div class="grid gap-2">
	<p class="text-caption text-muted-foreground">{SERVER_ACTIVITY_TITLE}</p>

	<ul class="grid max-h-64 gap-2 overflow-y-auto">
		{#if activity.lease}
			{@render row(
				leaseHolderName(activity.lease.holder),
				`borrowed the GPU, ${formatElapsedTime(activity.lease.held_ms + sinceMs)}`
			)}
		{/if}

		{#each activity.requests as request (request.id)}
			{@render row(activityRequestName(request), describeActivityRequest(request, sinceMs))}
		{/each}
	</ul>

	<p class="text-caption text-muted-foreground">{SERVER_ACTIVITY_NOTE}</p>
</div>
