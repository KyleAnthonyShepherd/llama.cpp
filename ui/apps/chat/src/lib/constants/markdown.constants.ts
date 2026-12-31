export const IMAGE_NOT_ERROR_BOUND_SELECTOR = 'img:not([data-error-bound])';

/** Data attributes for the markdown renderer DOM contract. */
export const MARKDOWN_DATA_ATTRS = {
	BLOCK_ID: 'data-block-id',
	CODE_ID: 'data-code-id',
	ERROR_BOUND: 'data-error-bound',
	ERROR_HANDLED: 'data-error-handled',
	LISTENER_BOUND: 'data-listener-bound',
	ORIGINAL_SRC: 'data-original-src'
} as const;

/** The least time between two renders of a reply that streams. */
export const MARKDOWN_UPDATE_MIN_INTERVAL_MS = 100;
/** The next render waits until this many times the last one's cost has passed: a quarter of the time at most. */
export const MARKDOWN_UPDATE_COST_FACTOR = 4;
/** However slow a render is, the text is never further behind than this. */
export const MARKDOWN_UPDATE_MAX_WAIT_MS = 1000;

/** Markdown structural markers used by `looksLikeMarkdown`. Inline / line-level. */
export const MARKDOWN = {
	ATX_HEADING_REGEX: /^#{1,6}\s+\S/,
	BLOCKQUOTE_REGEX: /^>\s+\S/,
	BOLD_REGEX: /\*\*[^*\n]+\*\*|__[^_\n]+__/,
	CODE_FENCE_REGEX: /^(```|~~~)/m,
	LINK_REGEX: /\[[^\]\n]+\]\([^)\s]+\)/,
	LIST_BULLET_REGEX: /^\s*[-*+]\s+\S/,
	LIST_NUMBERED_REGEX: /^\s*\d+[.)]\s+\S/,
	TABLE_SEPARATOR_REGEX: /^\s*\|?[\s:|-]+\|?\s*$/
} as const;
