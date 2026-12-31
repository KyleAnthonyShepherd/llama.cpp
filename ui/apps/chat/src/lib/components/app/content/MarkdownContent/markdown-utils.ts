/**
 * Utility functions for markdown processing in MarkdownContent component.
 */

import { MARKDOWN_DATA_ATTRS } from '#lib/constants/index.ts';

/**
 * Identifies a top-level block by its place in the whole reply.
 * @param node - The block, with its place in the text that was parsed
 * @param index - Its number in the reply, for a block without a place
 * @param base - Length of the text before the parsed part
 */
export function getBlockId(
	node: { position?: { end?: { offset?: number }; start?: { offset?: number } }; type?: string },
	index: number,
	base = 0
): string {
	const start = node.position?.start?.offset;
	const end = node.position?.end?.offset;

	return start != null && end != null
		? `hast-${base + start}-${base + end}`
		: `${node.type}-${index}`;
}

export interface CodeInfo {
	rawCode: string;
	language: string;
}

/**
 * Extracts code information from a button click target within a code block.
 * @param target - The clicked button element
 * @returns Object with rawCode and language, or null if extraction fails
 */
export function getCodeInfoFromTarget(target: HTMLElement): CodeInfo | null {
	const wrapper = target.closest('.code-block-wrapper');

	if (!wrapper) {
		console.error('No wrapper found');

		return null;
	}

	const codeElement = wrapper.querySelector<HTMLElement>(`code[${MARKDOWN_DATA_ATTRS.CODE_ID}]`);

	if (!codeElement) {
		console.error('No code element found in wrapper');

		return null;
	}

	const rawCode = codeElement.textContent ?? '';
	const languageLabel = wrapper.querySelector<HTMLElement>('.code-language');
	const language = languageLabel?.textContent?.trim() || 'text';

	return { language, rawCode };
}
