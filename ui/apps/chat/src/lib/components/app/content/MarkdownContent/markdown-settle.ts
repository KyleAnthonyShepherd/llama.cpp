/**
 * While a reply streams, only its end changes. The finished blocks before that end are settled:
 * they are never parsed again, so an update costs what the unfinished end costs, not what the
 * whole reply does. A block settles only where a full parse would give the same result.
 */

import { LATEX_TRIGGER_REGEXP, NEWLINE } from '#lib/constants/index.ts';
import { detectIncompleteCodeBlock } from '#lib/utils/code.ts';

/** Below this it is cheaper to parse the text again than to look for a cut. */
const MIN_SETTLE_CHARS = 1000;
/** A start that fails the checks is often followed by one that passes, never by many. */
const MAX_CUT_TRIES = 3;
// `[name]: url` and `[^1]: note` change how text anywhere in the reply reads
const DEFINITION_REGEX = /^[ \t>*+-]*\[[^\]\n]+\]:/m;
const FENCE_LINE_REGEX = /^ {0,3}`{3,}/gm;

export interface SettleNode {
	position?: { start?: { column?: number; offset?: number } };
}

export interface SettleCut {
	/** Blocks before the cut. */
	nodeCount: number;
	/** Length of the text before the cut as the parser saw it. */
	parsedLength: number;
	/** The same length in the text as it was received. */
	rawLength: number;
}

export function hasDefinitions(markdown: string): boolean {
	return markdown.includes(']:') && DEFINITION_REGEX.test(markdown);
}

/** Nothing in the text waits for a closing mark that could still come. */
function isClosed(text: string): boolean {
	if ((text.match(FENCE_LINE_REGEX)?.length ?? 0) % 2 !== 0) return false;

	if (detectIncompleteCodeBlock(text)) return false;

	if (!LATEX_TRIGGER_REGEXP.test(text)) return true;

	const count = (mark: string) => text.split(mark).length - 1;

	return count('$$') % 2 === 0 && count('\\[') === count('\\]') && count('\\(') === count('\\)');
}

/**
 * Finds how much of the text can be settled.
 *
 * @param raw - The text as received, from the last cut on
 * @param parsed - What `prepare` made of it, which is what the parser got
 * @param nodes - The top-level blocks of `parsed`
 * @param prepare - Turns received text into parser text
 */
export function findSettleCut(
	raw: string,
	parsed: string,
	nodes: SettleNode[],
	prepare: (raw: string) => string
): SettleCut | null {
	let tries = 0;

	for (let i = nodes.length - 1; i > 0 && tries < MAX_CUT_TRIES; i--) {
		const start = nodes[i].position?.start;

		if (start?.offset == null || start.column == null) return null;

		const parsedLength = start.offset - (start.column - 1);

		if (parsedLength < MIN_SETTLE_CHARS) return null;

		// while its first line is still being written, the block can turn out to belong to the
		// one before: "2" is a paragraph, "2." goes on with the list above it
		if (!parsed.includes(NEWLINE, start.offset)) continue;

		tries++;

		const rawLength = raw.length - (parsed.length - parsedLength);

		if (rawLength <= 0 || raw[rawLength - 1] !== NEWLINE) continue;

		const settled = raw.slice(0, rawLength);

		if (
			isClosed(settled) &&
			prepare(settled) === parsed.slice(0, parsedLength) &&
			prepare(raw.slice(rawLength)) === parsed.slice(parsedLength)
		) {
			return { nodeCount: i, parsedLength, rawLength };
		}
	}

	return null;
}
