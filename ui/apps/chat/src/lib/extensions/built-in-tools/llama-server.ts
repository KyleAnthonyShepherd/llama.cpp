/**
 * llama-server's own tools, from its `/tools` listing: the ones `--agent` turns on (files,
 * shell, the working folder), but those of a type another provider lists in their place.
 */

import { TOOL_SERVER_LABELS } from '#lib/constants/index.ts';
import { BuiltInTool, ToolSource } from '#lib/enums/index.ts';
import { parseToolArguments } from '#lib/extensions/built-in-tools/arguments.ts';
import { conversationCwd } from '#lib/extensions/built-in-tools/cwd.ts';
import type { ToolProvider, ToolProviderContext } from '#lib/extensions/points/tools.ts';
import { ToolsService } from '#lib/services/tools.service.ts';
import { backgroundTasksStore, toolsStore } from '#lib/stores/index.ts';
import type { ToolExecutionResult } from '#lib/types/index.ts';
import { askTool } from '#lib/utils/server-run.ts';

/**
 * A shell command shows its output as it comes, and can move to the background from its row
 * while it runs, as a task of the conversation.
 */
async function streamShellCommand(
	callId: string,
	args: Record<string, unknown>,
	{ conversationId, signal }: ToolProviderContext,
	update: (content: string) => void,
	runHeaders: Record<string, string>
): Promise<ToolExecutionResult> {
	const cwd = conversationCwd(conversationId);

	let accumulated = '';
	let isError = false;
	let isDone = false;

	// the first update creates the result message, so the output shows live
	update('');

	try {
		for await (const ev of ToolsService.streamTool(
			BuiltInTool.SERVER_EXEC_SHELL_COMMAND,
			args,
			signal,
			cwd,
			conversationId,
			runHeaders
		)) {
			if (ev.execId !== undefined) backgroundTasksStore.attach(conversationId, callId, ev.execId);

			if (ev.chunk !== null) {
				accumulated += ev.chunk;
				update(accumulated);
			}

			if (ev.done) {
				isDone = true;

				if (ev.error) {
					accumulated = accumulated ? `${accumulated}\nError: ${ev.error}` : `Error: ${ev.error}`;
					update(accumulated);
					isError = true;
				}

				break;
			}
		}
	} finally {
		backgroundTasksStore.forget(callId);
	}

	// fork: the connection dropped in the middle, the server still has the rest
	if (!isDone && Object.keys(runHeaders).length > 0) throw new TypeError('the output was cut off');

	return { content: accumulated, isError };
}

export const llamaServerToolProvider: ToolProvider = {
	entries: () => toolsStore.serverTools.map((definition) => ({ definition })),

	async execute(call, context) {
		const args = parseToolArguments(call.arguments);
		const { update } = context;

		return askTool({ ...context, callId: call.id }, (runHeaders, signal) => {
			if (call.name === BuiltInTool.SERVER_EXEC_SHELL_COMMAND && update) {
				return streamShellCommand(call.id, args, { ...context, signal }, update, runHeaders);
			}

			return ToolsService.executeTool(
				call.name,
				args,
				signal,
				conversationCwd(context.conversationId),
				context.conversationId,
				runHeaders
			);
		});
	},

	isConfigured: () => toolsStore.hasServerTools,
	label: TOOL_SERVER_LABELS[ToolSource.SERVER],
	source: ToolSource.SERVER
};
