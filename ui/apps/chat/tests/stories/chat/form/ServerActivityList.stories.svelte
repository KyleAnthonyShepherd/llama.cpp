<script lang="ts" module>
	import { defineMeta } from '@storybook/addon-svelte-csf';
	import ServerActivityList from '#lib/components/app/chat/ChatForm/ChatFormServerActivity/ServerActivityList.svelte';
	import type { ServerActivity, ServerActivityRequest } from '#lib/types/index.ts';
	import StateGallery from '$llama-ui-stories/helpers/StateGallery.svelte';
	import StateGalleryItem from '$llama-ui-stories/helpers/StateGalleryItem.svelte';

	// what the busy chip under the chat form opens: every open request of the server
	const { Story } = defineMeta({
		component: ServerActivityList,
		parameters: {
			layout: 'padded'
		},
		title: 'Llama Chat/Chat/ChatForm/ServerActivityList'
	});

	const request = (overrides: Partial<ServerActivityRequest>): ServerActivityRequest => ({
		age_ms: 42_000,
		client: 'Butler',
		generated: 310,
		id: 1,
		kind: 'chat',
		max: 800,
		mine: false,
		prompt: { done: 6400, total: 6400 },
		state: 'writing',
		...overrides
	});

	const activity = (overrides: Partial<ServerActivity>): ServerActivity => ({
		busy: true,
		last: null,
		lease: null,
		requests: [],
		slots: 1,
		...overrides
	});
</script>

<Story asChild name="States">
	<StateGallery columns={1}>
		<StateGalleryItem label="One served, two waiting">
			<ServerActivityList
				activity={activity({
					requests: [
						request({}),
						request({
							age_ms: 9000,
							client: 'iPhone browser',
							generated: 0,
							id: 2,
							state: 'waiting'
						}),
						request({
							age_ms: 3000,
							client: "Kyle's laptop",
							generated: 0,
							id: 3,
							mine: true,
							state: 'waiting'
						})
					]
				})}
			/>
		</StateGalleryItem>

		<StateGalleryItem label="Reading a prompt">
			<ServerActivityList
				activity={activity({
					requests: [
						request({ generated: 0, prompt: { done: 2752, total: 6400 }, state: 'reading' })
					]
				})}
			/>
		</StateGalleryItem>

		<StateGalleryItem label="The GPU is lent">
			<ServerActivityList
				activity={activity({
					lease: { expires_in_ms: 30_000, held_ms: 12_000, holder: 'toolbag-moss' },
					requests: [request({ state: 'paused' })]
				})}
			/>
		</StateGalleryItem>
	</StateGallery>
</Story>
