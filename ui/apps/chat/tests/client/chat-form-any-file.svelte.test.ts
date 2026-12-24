// Any file can be attached: text goes in the message, the rest is saved for the tools and the
// model gets the path.

import { FILE_INTAKE_MAX_BYTES, FILE_INTAKE_MAX_INLINE_TEXT_BYTES } from '#lib/constants/index.ts';
import { ToolsService } from '#lib/services/tools.service.ts';
import { toolsStore } from '#lib/stores/tools.svelte.ts';
import { processFilesToChatUploaded, saveFilesForTools } from '#lib/utils/browser-only.ts';
import { afterEach, expect, it, vi } from 'vitest';

const BINARY = new Uint8Array([0x37, 0x7a, 0xbc, 0xaf, 0, 0, 0, 0, 1, 2, 3, 4]);

function serveIntake(tool: string | null = 'files_put_file') {
	vi.spyOn(toolsStore, 'fileIntakeTool', 'get').mockReturnValue(tool);
	vi.spyOn(toolsStore, 'fileIntakePattern', 'get').mockReturnValue(tool ? /\.zip$/i : null);

	return vi.spyOn(ToolsService, 'executeTool').mockImplementation(async (_tool, params) => ({
		content: `saved: /inbox/${params.name}`,
		isError: false
	}));
}

afterEach(() => vi.restoreAllMocks());

it('saves a binary file of an unknown type and gives the model its path', async () => {
	const save = serveIntake();
	const [uploaded] = await processFilesToChatUploaded([new File([BINARY], 'site.7z')]);

	expect(save).toHaveBeenCalledOnce();
	expect(uploaded.name).toBe('site.7z');
	expect(uploaded.textContent).toContain('/inbox/site.7z');
	expect(await uploaded.file.text()).toBe(uploaded.textContent);
});

it('keeps text in the message, whatever its extension', async () => {
	const save = serveIntake();
	const [uploaded] = await processFilesToChatUploaded([new File(['depth 12.5 m'], 'log.xyz')]);

	expect(save).not.toHaveBeenCalled();
	expect(uploaded.textContent).toBe('depth 12.5 m');
});

it('saves a text that is too long for the message', async () => {
	const save = serveIntake();
	const text = 'x'.repeat(FILE_INTAKE_MAX_INLINE_TEXT_BYTES + 1);
	const [uploaded] = await processFilesToChatUploaded([new File([text], 'points.csv')]);

	expect(save).toHaveBeenCalledOnce();
	expect(uploaded.textContent).toContain('/inbox/points.csv');
});

it('saves a clip the model cannot hear', async () => {
	serveIntake();

	const [uploaded] = await saveFilesForTools([
		new File([BINARY], 'clip.wav', { type: 'audio/wav' })
	]);

	// a text note from here on, so the message does not carry it as audio
	expect(uploaded.type).toBe('text/plain');
	expect(uploaded.textContent).toContain('/inbox/clip.wav');
});

it('refuses a file over the limit without sending it', async () => {
	const save = serveIntake();
	const file = new File([BINARY], 'big.zip');

	Object.defineProperty(file, 'size', { value: FILE_INTAKE_MAX_BYTES + 1 });

	expect(await processFilesToChatUploaded([file])).toEqual([]);
	expect(save).not.toHaveBeenCalled();
});

it('leaves unknown files alone when the server has no intake tool', async () => {
	const save = serveIntake(null);
	const [uploaded] = await processFilesToChatUploaded([new File([BINARY], 'site.7z')]);

	expect(save).not.toHaveBeenCalled();
	expect(uploaded.name).toBe('site.7z');
});
