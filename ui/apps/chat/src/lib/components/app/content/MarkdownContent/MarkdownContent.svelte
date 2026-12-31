<script lang="ts">
	import '#lib/styles/katex-custom.scss';
	import {
		getDiagramButtonAction,
		renderMermaidDiagrams,
		renderSvgDiagrams,
		toggleDiagramSource
	} from './markdown-diagrams';
	import { getMarkdownProcessor, type MarkdownProcessor } from './markdown-processor';
	import { findSettleCut, hasDefinitions } from './markdown-settle';
	import { getBlockId, getCodeInfoFromTarget } from './markdown-utils';
	import MarkdownSurface from './MarkdownSurface.svelte';
	import { SAFE_HTML_CONFIG } from './safe-html-config';
	import {
		ActionIconCopyToClipboard,
		CodeBlockActions,
		DialogCodePreview,
		DialogMermaidPreview
	} from '#lib/components/app/index.ts';
	import {
		CODE_BLOCK_CLASS,
		IMAGE_NOT_ERROR_BOUND_SELECTOR,
		MARKDOWN_DATA_ATTRS,
		MARKDOWN_UPDATE_COST_FACTOR,
		MARKDOWN_UPDATE_MAX_WAIT_MS,
		MARKDOWN_UPDATE_MIN_INTERVAL_MS,
		MERMAID_BLOCK_CLASS,
		MERMAID_LANGUAGE,
		SVG
	} from '#lib/constants/index.ts';
	import { AttachmentType, BooleanString, ColorMode, UrlProtocol } from '#lib/enums/index.ts';
	import { createStickToBottom } from '#lib/hooks/use-stick-to-bottom.svelte.ts';
	import { mediaGalleryStore } from '#lib/stores/index.ts';
	import type { DatabaseMessageExtra } from '#lib/types/database.js';
	import {
		copyCodeToClipboard,
		copyToClipboard,
		getImageErrorFallbackHtml,
		loadHighlightTheme,
		preprocessLaTeX,
		splitGluedClosingCodeFences
	} from '#lib/utils/index.ts';
	import {
		detectIncompleteCodeBlock,
		highlightCode,
		type IncompleteCodeBlock
	} from '#lib/utils/index.ts';
	import { sanitizeSvg } from '#lib/utils/sanitize-svg.ts';
	import { mountSvgShadow } from '#lib/utils/svg-shadow.ts';
	import DOMPurify from 'dompurify';
	import type { Root as HastRoot } from 'hast';
	import type { Root as MdastRoot } from 'mdast';
	import { mode } from 'mode-watcher';
	import { onDestroy, tick, untrack } from 'svelte';

	interface Props {
		attachments?: DatabaseMessageExtra[];
		content: string;
		class?: string;
		disableMath?: boolean;
		/** Render raw HTML found in the markdown (sanitized) instead of escaping it. */
		allowHtml?: boolean;
	}

	interface MarkdownBlock {
		id: string;
		html: string;
	}

	let {
		allowHtml = false,
		attachments,
		class: className = '',
		content,
		disableMath = false
	}: Props = $props();

	let containerRef = $state<HTMLDivElement>();
	let renderedBlocks = $state.raw<MarkdownBlock[]>([]);
	let unstableBlockHtml = $state('');
	let incompleteCodeBlock = $state<IncompleteCodeBlock | null>(null);
	const streamingSvgCode = $derived.by(() => {
		const block = incompleteCodeBlock;

		if (!block) return null;

		if (block.language === SVG.LANGUAGE) return block.code;

		if (block.language === SVG.XML_LANGUAGE && block.code.trimStart().startsWith(SVG.TAG_PREFIX))
			return block.code;

		return null;
	});
	const liveSvgHtml = $derived(streamingSvgCode !== null ? sanitizeSvg(streamingSvgCode) : '');

	// Derived rather than called inline in the template so it only recomputes when
	// the block actually changes. Auto-detection is disabled while streaming: it
	// costs ~38ms a call and re-guesses the language on every chunk.
	const streamingCodeHtml = $derived(
		incompleteCodeBlock
			? highlightCode(incompleteCodeBlock.code, incompleteCodeBlock.language || 'text', false)
			: ''
	);
	let previewDialogOpen = $state(false);
	let previewCode = $state('');
	let previewLanguage = $state('text');
	let mermaidPreviewOpen = $state(false);
	let mermaidPreviewSvgHtml = $state('');
	let svgPreviewLive = $state(false);
	let streamingSvgHost = $state<HTMLDivElement | null>(null);

	// While the zoom dialog is open on a streaming svg, mirror the live render into it
	$effect(() => {
		if (svgPreviewLive && liveSvgHtml) mermaidPreviewSvgHtml = liveSvgHtml;
	});

	// Mount the streaming svg into its shadow host on every chunk so it renders live
	$effect(() => {
		if (streamingSvgHost) mountSvgShadow(streamingSvgHost, liveSvgHtml, SVG.INLINE_SHADOW_STYLE);
	});

	let streamingCodeScrollContainer = $state<HTMLDivElement>();

	// Follows the code that streams into the fixed-height block below.
	const streamingScroll = createStickToBottom();

	let pendingMarkdown: string | null = null;
	let isProcessing = false;
	let isDestroyed = false;
	let nextUpdateAt = 0;

	// Per-instance cache of the finished blocks by id, gone with the component
	const CACHE_KEY_PLAIN = 'plain';
	const CACHE_KEY_ALLOW_HTML = 'allow-html';
	// eslint-disable-next-line svelte/prefer-svelte-reactivity -- never read by the template
	const blockCache = new Map<string, { block: MarkdownBlock; source: string }>();
	let previousProcessor: MarkdownProcessor | null = null;
	let previousRaw = '';

	// The start of the reply that is not parsed again, and its blocks
	let settledBlocks: MarkdownBlock[] = [];
	let settledParsedLength = 0;
	let settledRaw = '';

	/**
	 * Removes click event listeners from copy and preview buttons.
	 * Called on component destroy.
	 */
	function cleanupEventListeners() {
		if (!containerRef) return;

		const copyButtons = containerRef.querySelectorAll<HTMLButtonElement>('.copy-code-btn');
		const previewButtons = containerRef.querySelectorAll<HTMLButtonElement>('.preview-code-btn');

		for (const button of copyButtons) {
			button.removeEventListener('click', handleCopyClick);
		}

		for (const button of previewButtons) {
			button.removeEventListener('click', handlePreviewClick);
		}
	}

	/**
	 * Renders one finished top-level block to HTML with the full plugin pipeline (GFM, math,
	 * syntax highlighting, etc.) on a tree of its own. A block whose place and source are those
	 * of the last time is the same object as then, so its DOM stays as it is.
	 */
	async function renderBlock(
		processorInstance: MarkdownProcessor,
		node: MdastRoot['children'][number],
		index: number,
		parsed: string,
		base: number
	): Promise<MarkdownBlock> {
		const start = node.position?.start.offset;
		const end = node.position?.end.offset;
		const id = getBlockId(node, index, base);
		// the rendered HTML also depends on allowHtml (sanitized raw vs escaped)
		const source = `${allowHtml ? CACHE_KEY_ALLOW_HTML : CACHE_KEY_PLAIN}:${parsed.slice(start, end)}`;
		const cached = blockCache.get(id);

		if (cached?.source === source) return cached.block;

		const block = { html: await renderNode(processorInstance, node), id };

		blockCache.set(id, { block, source });

		return block;
	}

	async function renderNode(
		processorInstance: MarkdownProcessor,
		node: MdastRoot['children'][number]
	): Promise<string> {
		const transformedRoot = (await processorInstance.run({
			children: [node],
			type: 'root'
		})) as HastRoot;
		const html = processorInstance.stringify(transformedRoot);

		return allowHtml ? (DOMPurify.sanitize(html, SAFE_HTML_CONFIG) as unknown as string) : html;
	}

	/**
	 * Handles click events on copy buttons within code blocks.
	 * Copies the raw code content to the clipboard.
	 * @param event - The click event from the copy button
	 */
	async function handleCopyClick(event: Event) {
		event.preventDefault();
		event.stopPropagation();

		const target = event.currentTarget as HTMLButtonElement | null;

		if (!target) {
			return;
		}

		const info = getCodeInfoFromTarget(target);

		if (!info) {
			return;
		}

		try {
			await copyCodeToClipboard(info.rawCode);
		} catch (error) {
			console.error('Failed to copy code:', error);
		}
	}

	/**
	 * Handles preview dialog open state changes.
	 * Clears preview content when dialog is closed.
	 * @param open - Whether the dialog is being opened or closed
	 */
	function handlePreviewDialogOpenChange(open: boolean) {
		previewDialogOpen = open;

		if (!open) {
			previewCode = '';
			previewLanguage = 'text';
		}
	}

	/**
	 * Handles click events on preview buttons within HTML code blocks.
	 * Opens a preview dialog with the rendered HTML content.
	 * @param event - The click event from the preview button
	 */
	function handlePreviewClick(event: Event) {
		event.preventDefault();
		event.stopPropagation();

		const target = event.currentTarget as HTMLButtonElement | null;

		if (!target) {
			return;
		}

		const info = getCodeInfoFromTarget(target);

		if (!info) {
			return;
		}

		previewCode = info.rawCode;
		previewLanguage = info.language;
		previewDialogOpen = true;
	}

	/** What the parser gets for a piece of received text. */
	function prepareMarkdown(raw: string): string {
		// Text glued to a closing code fence is not a fence to the parser -
		// the block would swallow it. Split it onto its own line first.
		return preprocessLaTeX(splitGluedClosingCodeFences(raw));
	}

	function resetSettled() {
		settledRaw = '';
		settledParsedLength = 0;
		settledBlocks = [];
	}

	/**
	 * Processes markdown content into stable and unstable HTML blocks.
	 * Only the text after the settled blocks is parsed, see markdown-settle.ts. Its last block is
	 * re-rendered each time, and an incomplete code block at the end is rendered on its own.
	 * @param rawMarkdown - The raw markdown string to process
	 */
	async function processMarkdown(rawMarkdown: string) {
		const processorInstance = getMarkdownProcessor({ allowHtml, attachments, disableMath });

		// Early exit if content unchanged (can happen with rapid coalescing)
		if (rawMarkdown === previousRaw && processorInstance === previousProcessor) return;

		if (processorInstance !== previousProcessor) {
			blockCache.clear();
			resetSettled();
		} else if (!rawMarkdown.startsWith(settledRaw) || hasDefinitions(rawMarkdown)) {
			resetSettled();
		}

		previousProcessor = processorInstance;
		previousRaw = rawMarkdown;

		if (!rawMarkdown) {
			blockCache.clear();
			renderedBlocks = [];
			unstableBlockHtml = '';
			incompleteCodeBlock = null;

			return;
		}

		const tail = splitGluedClosingCodeFences(rawMarkdown.slice(settledRaw.length));
		const incompleteBlock = detectIncompleteCodeBlock(tail);
		const complete = incompleteBlock ? tail.slice(0, incompleteBlock.openingIndex) : tail;
		const parsed = preprocessLaTeX(complete);
		const nodes = processorInstance.parse(parsed).children;
		// before an incomplete code block everything is finished, else the last block may still grow
		const stableCount = incompleteBlock ? nodes.length : Math.max(nodes.length - 1, 0);
		const blocks: MarkdownBlock[] = [];

		for (let index = 0; index < stableCount; index++) {
			blocks.push(
				await renderBlock(
					processorInstance,
					nodes[index],
					settledBlocks.length + index,
					parsed,
					settledParsedLength
				)
			);
		}

		const unstableHtml =
			nodes.length > stableCount ? await renderNode(processorInstance, nodes[stableCount]) : '';

		renderedBlocks = [...settledBlocks, ...blocks];

		if (incompleteBlock) {
			unstableBlockHtml = '';
			incompleteCodeBlock = incompleteBlock;
		} else {
			incompleteCodeBlock = null;
			await tick(); // Force DOM sync before updating unstable HTML block
			unstableBlockHtml = unstableHtml;
		}

		if (hasDefinitions(rawMarkdown)) return;

		// the received text up to where `complete` ends
		const receivedLength = rawMarkdown.length - (tail.length - complete.length);
		const cut = findSettleCut(
			rawMarkdown.slice(settledRaw.length, receivedLength),
			parsed,
			nodes,
			prepareMarkdown
		);

		if (!cut) return;

		settledBlocks = [...settledBlocks, ...blocks.slice(0, cut.nodeCount)];
		settledParsedLength += cut.parsedLength;
		settledRaw = rawMarkdown.slice(0, settledRaw.length + cut.rawLength);
	}

	/**
	 * Attaches click event listeners to copy and preview buttons in code blocks.
	 * Uses data-listener-bound attribute to prevent duplicate bindings.
	 */
	function setupCodeBlockActions() {
		if (!containerRef) return;

		const wrappers = containerRef.querySelectorAll<HTMLElement>('.code-block-wrapper');

		for (const wrapper of wrappers) {
			const copyButton = wrapper.querySelector<HTMLButtonElement>('.copy-code-btn');
			const previewButton = wrapper.querySelector<HTMLButtonElement>('.preview-code-btn');

			if (
				copyButton &&
				copyButton.getAttribute(MARKDOWN_DATA_ATTRS.LISTENER_BOUND) !== BooleanString.TRUE
			) {
				copyButton.setAttribute(MARKDOWN_DATA_ATTRS.LISTENER_BOUND, BooleanString.TRUE);
				copyButton.addEventListener('click', handleCopyClick);
			}

			if (
				previewButton &&
				previewButton.getAttribute(MARKDOWN_DATA_ATTRS.LISTENER_BOUND) !== BooleanString.TRUE
			) {
				previewButton.setAttribute(MARKDOWN_DATA_ATTRS.LISTENER_BOUND, BooleanString.TRUE);
				previewButton.addEventListener('click', handlePreviewClick);
			}
		}
	}

	/**
	 * Attaches error handlers to images to show fallback UI when loading fails (e.g., CORS).
	 * Uses data-error-bound attribute to prevent duplicate bindings.
	 */
	function setupImageErrorHandlers() {
		if (!containerRef) return;

		const images = containerRef.querySelectorAll<HTMLImageElement>(IMAGE_NOT_ERROR_BOUND_SELECTOR);

		for (const img of images) {
			img.setAttribute(MARKDOWN_DATA_ATTRS.ERROR_BOUND, BooleanString.TRUE);
			img.addEventListener('error', handleImageError);
		}
	}

	/**
	 * Opens the mermaid diagram in a full-screen preview dialog with zoom/pan support.
	 * Also handles copy and preview button clicks for mermaid blocks.
	 * Uses event delegation: a single handler on the container.
	 */
	async function handleContentClick(event: MouseEvent) {
		const target = event.target as HTMLElement;
		// an attachment's image opens the conversation's slideshow at it
		const image = target.closest('img');
		const attachment =
			image &&
			attachments?.find(
				(extra) =>
					extra.type === AttachmentType.IMAGE && extra.base64Url === image.getAttribute('src')
			);

		if (attachment) {
			event.preventDefault();
			mediaGalleryStore.show(attachment);

			return;
		}

		if (toggleDiagramSource(target)) {
			event.preventDefault();
			event.stopPropagation();

			return;
		}

		const action = getDiagramButtonAction(target);

		if (action) {
			event.preventDefault();
			event.stopPropagation();

			if ('copy' in action) {
				try {
					await copyToClipboard(action.copy);
				} catch (error) {
					console.error('Failed to copy diagram source:', error);
				}

				return;
			}

			mermaidPreviewSvgHtml = action.previewSvg;
			svgPreviewLive = false;
			mermaidPreviewOpen = true;

			return;
		}

		// A click on the header chrome targets the action buttons, never the
		// diagram. Guard so a header click can not fall through to the click to
		// zoom branches below, whatever the scroll position or stacking.
		if (target.closest(`.${CODE_BLOCK_CLASS.HEADER}`)) return;

		// Open preview when clicking the svg block itself. A final block carries its
		// source, a streaming block does not and is mirrored live into the dialog.
		const svgEl = target.closest(`.${SVG.BLOCK_CLASS}`);

		if (svgEl) {
			const source = svgEl.getAttribute(SVG.SOURCE_ATTR);

			if (source !== null) {
				mermaidPreviewSvgHtml = sanitizeSvg(source);
				svgPreviewLive = false;
			} else {
				svgPreviewLive = true;
			}

			mermaidPreviewOpen = true;

			return;
		}

		// Otherwise, open preview when clicking on the mermaid diagram itself
		const mermaidEl = target.closest(`.${MERMAID_BLOCK_CLASS}`);

		if (!mermaidEl) return;

		const svg = mermaidEl.querySelector('svg');

		if (!svg) return;

		mermaidPreviewSvgHtml = svg.outerHTML;
		svgPreviewLive = false;
		mermaidPreviewOpen = true;
	}

	/**
	 * Handles mermaid preview dialog open state changes.
	 * Cleans up SVG content when dialog is closed.
	 */
	function handleMermaidPreviewOpenChange(open: boolean) {
		mermaidPreviewOpen = open;

		if (!open) {
			mermaidPreviewSvgHtml = '';
			svgPreviewLive = false;
		}
	}

	/**
	 * Handles image load errors by replacing the image with a fallback UI.
	 * Shows a placeholder with a link to open the image in a new tab.
	 */
	function handleImageError(event: Event) {
		const img = event.target as HTMLImageElement;

		if (!img || !img.src) return;

		// Don't handle data URLs or already-handled images
		if (
			img.src.startsWith(UrlProtocol.DATA) ||
			img.getAttribute(MARKDOWN_DATA_ATTRS.ERROR_HANDLED) === BooleanString.TRUE
		)
			return;

		img.setAttribute(MARKDOWN_DATA_ATTRS.ERROR_HANDLED, BooleanString.TRUE);

		const src = img.src;
		// Create fallback element
		const fallback = document.createElement('div');

		fallback.className = 'image-load-error';
		fallback.innerHTML = getImageErrorFallbackHtml(src);

		// Replace image with fallback
		img.parentNode?.replaceChild(fallback, img);
	}

	/**
	 * Queues markdown for processing with coalescing support.
	 * Only processes the latest markdown when multiple updates arrive quickly, and leaves time
	 * between two updates: a stream sends far more of them than a reader can follow, and each
	 * one costs a parse, a layout and a paint.
	 * @param markdown - The markdown content to render
	 */
	async function updateRenderedBlocks(markdown: string) {
		pendingMarkdown = markdown;

		if (isProcessing) {
			return;
		}

		isProcessing = true;

		try {
			while (pendingMarkdown !== null) {
				// During this, new chunks coalesce into pendingMarkdown, so we always render
				// the latest state. The first content of a component renders at once.
				const wait = nextUpdateAt - performance.now();

				if (wait > 0) await new Promise((resolve) => setTimeout(resolve, wait));

				if (isDestroyed) return;

				const nextMarkdown: string = pendingMarkdown;
				const startedAt = performance.now();

				pendingMarkdown = null;

				await processMarkdown(nextMarkdown);
				await tick();

				const cost = performance.now() - startedAt;

				nextUpdateAt =
					startedAt +
					Math.max(
						MARKDOWN_UPDATE_MIN_INTERVAL_MS,
						Math.min(cost * MARKDOWN_UPDATE_COST_FACTOR, cost + MARKDOWN_UPDATE_MAX_WAIT_MS)
					);
			}
		} catch (error) {
			console.error('Failed to process markdown:', error);
			resetSettled();
			previousRaw = '';
			renderedBlocks = [];
			unstableBlockHtml = markdown.replace(/\n/g, '<br>');
		} finally {
			isProcessing = false;
		}
	}

	$effect(() => {
		const currentMode = mode.current;
		const isDark = currentMode === ColorMode.DARK;

		loadHighlightTheme(isDark);
	});

	$effect(() => {
		const markdown = content;

		// the first part runs in this effect: what it reads must not run the effect again
		untrack(() => void updateRenderedBlocks(markdown));
	});

	$effect(() => {
		const hasRenderedBlocks = renderedBlocks.length > 0;
		const hasUnstableBlock = Boolean(unstableBlockHtml);

		if ((hasRenderedBlocks || hasUnstableBlock) && containerRef) {
			setupCodeBlockActions();
			setupImageErrorHandlers();
			renderMermaidDiagrams(containerRef);
			renderSvgDiagrams(containerRef);
		}
	});

	// Follow the streaming code block while the reader stays at its bottom; the
	// resize observer does the pinning, so no polling for a stable height.
	$effect(() => {
		streamingScroll.attach(streamingCodeScrollContainer);

		return () => streamingScroll.detach();
	});

	onDestroy(() => {
		isDestroyed = true;
		cleanupEventListeners();
	});
</script>

<MarkdownSurface bind:ref={containerRef} class={className} onclick={handleContentClick}>
	{#each renderedBlocks as block (block.id)}
		<div class="markdown-block" {...{ [MARKDOWN_DATA_ATTRS.BLOCK_ID]: block.id }}>
			{@html block.html}
		</div>
	{/each}

	{#if unstableBlockHtml}
		<div
			class="markdown-block markdown-block--unstable"
			{...{ [MARKDOWN_DATA_ATTRS.BLOCK_ID]: 'unstable' }}
		>
			<!-- eslint-disable-next-line no-at-html-tags -->
			{@html unstableBlockHtml}
		</div>
	{/if}

	{#if incompleteCodeBlock}
		{#if incompleteCodeBlock.language === MERMAID_LANGUAGE}
			<div class="mermaid-block-wrapper streaming-mermaid-block">
				<div class="code-block-header">
					<span class="code-language">mermaid</span>

					<div class="code-block-actions">
						<ActionIconCopyToClipboard
							ariaLabel="Diagram incomplete"
							canCopy={false}
							text={incompleteCodeBlock.code}
						/>
					</div>
				</div>

				<div class="mermaid-loading-placeholder">
					<span class="mermaid-loading-text">Generating diagram...</span>
				</div>
			</div>
		{:else if streamingSvgCode !== null}
			<div class="svg-block-wrapper streaming-svg-block">
				<div class="code-block-header">
					<span class="code-language">svg</span>

					<div class="code-block-actions">
						<ActionIconCopyToClipboard
							ariaLabel="Diagram incomplete"
							canCopy={false}
							text={incompleteCodeBlock.code}
						/>
					</div>
				</div>

				{#if liveSvgHtml}
					<div class="svg-scroll-container">
						<div class={SVG.BLOCK_CLASS}>
							<div bind:this={streamingSvgHost}></div>
						</div>
					</div>
				{:else}
					<div class="mermaid-loading-placeholder">
						<span class="mermaid-loading-text">Rendering svg...</span>
					</div>
				{/if}
			</div>
		{:else}
			<div class="code-block-wrapper streaming-code-block relative">
				<div class="code-block-header">
					<span class="code-language">{incompleteCodeBlock.language || 'text'}</span>

					<CodeBlockActions
						code={incompleteCodeBlock.code}
						disabled
						language={incompleteCodeBlock.language || 'text'}
						onPreview={(code, lang) => {
							previewCode = code;
							previewLanguage = lang;
							previewDialogOpen = true;
						}}
					/>
				</div>

				<div
					bind:this={streamingCodeScrollContainer}
					class="streaming-code-scroll-container"
					onscroll={() => streamingScroll.handleScroll()}
				>
					<pre class="streaming-code-pre"><code
							class="hljs language-{incompleteCodeBlock.language || 'text'}"
							>{@html streamingCodeHtml}</code
						></pre>
				</div>
			</div>
		{/if}
	{/if}
</MarkdownSurface>

<DialogCodePreview
	code={previewCode}
	language={previewLanguage}
	onOpenChange={handlePreviewDialogOpenChange}
	open={previewDialogOpen}
/>

<DialogMermaidPreview
	onOpenChange={handleMermaidPreviewOpenChange}
	open={mermaidPreviewOpen}
	svgHtml={mermaidPreviewSvgHtml}
/>
