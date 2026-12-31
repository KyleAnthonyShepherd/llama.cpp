// A streamed reply is parsed from its last settled block on. Whatever the text and however it is
// cut into chunks, the blocks must be those of a parse of the whole reply.

import { getMarkdownProcessor } from '#lib/components/app/content/MarkdownContent/markdown-processor.ts';
import {
	findSettleCut,
	hasDefinitions
} from '#lib/components/app/content/MarkdownContent/markdown-settle.ts';
import { getBlockId } from '#lib/components/app/content/MarkdownContent/markdown-utils.ts';
import { detectIncompleteCodeBlock, splitGluedClosingCodeFences } from '#lib/utils/code.ts';
import { preprocessLaTeX } from '#lib/utils/latex-protection.ts';
import { describe, expect, it } from 'vitest';

const processor = getMarkdownProcessor({});
const prepare = (raw: string) => preprocessLaTeX(splitGluedClosingCodeFences(raw));

/** The blocks of a text: where each is in the whole reply, and its source. */
function parse(raw: string, base = 0) {
	const text = splitGluedClosingCodeFences(raw);
	const open = detectIncompleteCodeBlock(text);
	const complete = open ? text.slice(0, open.openingIndex) : text;
	const parsed = preprocessLaTeX(complete);
	const nodes = processor.parse(parsed).children;

	return {
		blocks: nodes.map((node, i) => ({
			id: getBlockId(node, i, base),
			source: parsed.slice(node.position?.start.offset, node.position?.end.offset),
			type: node.type
		})),
		code: open?.code,
		nodes,
		parsed,
		received: raw.slice(0, raw.length - (text.length - complete.length))
	};
}

const filler = (n: number) =>
	`Paragraph ${n} says that the fit is ${n / 10} ft off on the **east side** of the lot, and that the \`terrain\` map follows the slope, so the stall lines should be checked again.\n\n`;
const fill = (n: number) => Array.from({ length: n }, (_, i) => filler(i)).join('');
const TEXTS: Record<string, string> = {
	'code blocks': `${fill(9)}\`\`\`ts\nlet a = 1;\n\n# no heading\n\`\`\`\n\n${fill(9)}\`\`\`\nlet b;\n\`\`\`now some text glued on\n\n${fill(8)}`,
	'code in a list': `${fill(8)}1. first\n\n   \`\`\`sh\n   ls\n   \`\`\`\n\n2. second\n\n${fill(8)}3. third\n`,
	'headings and rules': `${fill(7)}# One\ntext\nTitle\n===\n\n---\n${fill(7)}Sub\n---\ntext\n\n***\n\n${fill(7)}`,
	'html and quotes': `${fill(7)}<div>\nraw *text*\n\n</div>\n\n> quoted\nlazy\n\n> again\n\n${fill(8)}> - a\n>\n> - b\n\n${fill(4)}`,
	'lists that go on': `${fill(8)}1. one\n\n2. two\n\n   more of two\n\n3. three\n\n${fill(7)}- a\n\n- b\n\n    indented\n\n* c\n\n+ d\n\n${fill(5)}`,
	math: `${fill(7)}It costs $5 and $7.\n\n$$\nx^2\n$$\n\nInline \\(a+b\\) and \\[c\\\\d\\] end.\n\n${fill(7)}\\[\ne = mc^2\n\\]\n\nand $y$ too\n\n${fill(7)}`,
	'math that never closes': `${fill(7)}An open $$ here.\n\n${fill(7)}And \\[ there.\n\n${fill(5)}closed $$ late \\] both\n\n${fill(3)}`,
	plain: fill(30),
	'reference links': `${fill(8)}See [the map][m] and a note[^1].\n\n${fill(8)}[m]: http://example.com\n\n[^1]: The note.\n\n${fill(5)}`,
	tables: `${fill(8)}| a | b |\n|---|---|\n| 1 | 2 |\n\n${fill(8)}a | b\n--|--\n1 | 2\n${fill(6)}`,
	'tilde fence': `${fill(8)}~~~\n\`\`\`\nx\n~~~\n\n${fill(8)}\`\`\`\ny\n\`\`\`\n\n${fill(4)}`,
	'windows lines': fill(20).replaceAll('\n', '\r\n')
};

function random(seed: number) {
	return () => (seed = (seed * 16807) % 2147483647) / 2147483647;
}

describe('settled blocks', () => {
	for (const [name, text] of Object.entries(TEXTS)) {
		it(`gives the blocks of a full parse: ${name}`, () => {
			for (const seed of [1, 2]) {
				const next = random(seed);

				let settled: ReturnType<typeof parse>['blocks'] = [];
				let settledParsed = 0;
				let settledRaw = 0;

				for (let end = 1; end <= text.length; end += next() < 0.5 ? 1 : Math.ceil(next() * 160)) {
					const raw = text.slice(0, end);

					if (hasDefinitions(raw)) settledRaw = settledParsed = settled.length = 0;

					const tail = parse(raw.slice(settledRaw), settledParsed);
					const whole = parse(raw);

					expect([...settled, ...tail.blocks]).toEqual(whole.blocks);
					expect(tail.code).toBe(whole.code);

					if (hasDefinitions(raw)) continue;

					const cut = findSettleCut(tail.received, tail.parsed, tail.nodes, prepare);

					if (!cut) continue;

					settled = [...settled, ...tail.blocks.slice(0, cut.nodeCount)];
					settledParsed += cut.parsedLength;
					settledRaw += cut.rawLength;
				}
			}
		}, 30_000);
	}

	it('keeps the parsed part small on a long reply', () => {
		const text = fill(200);

		let settledRaw = 0;
		let longest = 0;

		for (let end = 100; end <= text.length; end += 100) {
			const tail = parse(text.slice(settledRaw, end));

			longest = Math.max(longest, end - settledRaw);
			settledRaw += findSettleCut(tail.received, tail.parsed, tail.nodes, prepare)?.rawLength ?? 0;
		}

		expect(text.length).toBeGreaterThan(30_000);
		expect(longest).toBeLessThan(1_500);
	});
});
