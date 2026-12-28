<script lang="ts">
	// The chip under the chat form that says somebody else uses the server, and the list of
	// requests it opens. Not there while the server is idle or works for this chat only.
	import ServerActivityList from './ServerActivityList.svelte';
	import { buttonVariants } from '@ggml-org/llama-ui/ui/button';
	import * as Popover from '@ggml-org/llama-ui/ui/popover';
	import {
		CHAT_FORM_CONTROL_TEXT_CLASS,
		SERVER_ACTIVITY_BUSY_PREFIX
	} from '#lib/constants/index.ts';
	import { chatStore, serverActivityStore as store, serverStore } from '#lib/stores/index.ts';
	import { untrack } from 'svelte';

	// a hidden tab does not ask
	let isHidden = $state(globalThis.document?.hidden ?? false);

	// not before /props answered: until then the API key may be missing
	const isWatching = $derived(!isHidden && serverStore.isModelMode);

	$effect(() => {
		if (isWatching) return untrack(() => store.watch());
	});

	$effect(() => {
		const isLoading = chatStore.isLoading;

		untrack(() => store.setOwnReplyRunning(isLoading));
	});

	const chip = $derived(store.chip);
	const more = $derived(chip && chip.others > 0 ? ` +${chip.others}` : '');
</script>

<svelte:document onvisibilitychange={() => (isHidden = document.hidden)} />

{#if chip && store.activity}
	<Popover.Root>
		<Popover.Trigger
			aria-label="{SERVER_ACTIVITY_BUSY_PREFIX}{chip.name}{more}"
			class={[
				buttonVariants({ class: CHAT_FORM_CONTROL_TEXT_CLASS, size: 'xs', variant: 'ghost' }),
				'min-w-0 text-muted-foreground'
			]}
			data-server-activity-chip
		>
			<span
				aria-hidden="true"
				class="status-lamp orb-warning size-2 shrink-0 animate-pulse rounded-full"
			></span>

			<!-- a phone has room for the name only -->
			<span class="max-w-56 truncate">
				<span class="max-md:hidden">{SERVER_ACTIVITY_BUSY_PREFIX}</span>{chip.name}
			</span>

			{#if more}
				<span class="tabular-nums">{more}</span>
			{/if}
		</Popover.Trigger>

		<Popover.Content align="start" class="w-80 max-w-[calc(100vw-2rem)] p-3" side="top">
			<ServerActivityList activity={store.activity} sinceMs={store.sinceMs} />
		</Popover.Content>
	</Popover.Root>
{/if}
