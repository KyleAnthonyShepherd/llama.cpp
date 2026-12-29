import { MessageRole } from '#lib/enums/index.ts';
import type { ApiChatCompletionToolCall, ApiChatMessageData } from '#lib/types/api.d.ts';

const EMPTY_ARGUMENTS = '{}';
/** The same text as in server-run.cpp, which answers such a call while the page is away. */
const TOOL_ARGUMENTS_CUT_ERROR =
	'the arguments of this tool call were cut off or are not valid JSON, so the tool did not run. Send the call again with complete arguments.';

/**
 * Drop the tool calls a stopped stream left with cut-off arguments, and the
 * tool results that answer them. The server parses every call's arguments as
 * JSON and rejects the whole request when one doesn't parse, so a call cut
 * off mid-stream would otherwise break every request after it. A call with
 * no arguments at all is kept and sent with `{}`.
 *
 * fork: a cut-off call that has a result did run and fail. It is sent with `{}` and its result,
 * so the model reads the error and can call again.
 */
export function dropIncompleteToolCalls(messages: ApiChatMessageData[]): ApiChatMessageData[] {
	const droppedIds = new Set<string>();
	const result: ApiChatMessageData[] = [];
	const answeredIds = new Set(messages.map((message) => message.tool_call_id).filter(Boolean));

	for (const message of messages) {
		if (
			message.role === MessageRole.TOOL &&
			message.tool_call_id &&
			droppedIds.has(message.tool_call_id)
		) {
			continue;
		}

		if (!message.tool_calls?.length) {
			result.push(message);

			continue;
		}

		const calls = message.tool_calls;
		const kept: ApiChatCompletionToolCall[] = [];

		for (const call of calls) {
			const sendable = sendableToolCall(call, !!call.id && answeredIds.has(call.id));

			if (sendable) {
				kept.push(sendable);
			} else if (call.id) {
				droppedIds.add(call.id);
			}
		}

		if (kept.length === calls.length && kept.every((call, i) => call === calls[i])) {
			result.push(message);

			continue;
		}

		const { tool_calls: _dropped, ...rest } = message;

		// fork: the server rejects an assistant message that has no content and no tool calls
		result.push(
			kept.length > 0 ? { ...rest, tool_calls: kept } : { ...rest, content: rest.content ?? '' }
		);
	}

	return result;
}

/** The call as it can be sent, or null when its name or arguments were cut off. */
function sendableToolCall(
	call: ApiChatCompletionToolCall,
	hasResult: boolean
): ApiChatCompletionToolCall | null {
	if (!call.function?.name) return null;

	const args = call.function.arguments;
	const withoutArguments = {
		...call,
		function: { ...call.function, arguments: EMPTY_ARGUMENTS }
	};

	if (!args?.trim()) return withoutArguments;

	if (parseJsonObject(args)) return call;

	return hasResult ? withoutArguments : null;
}

/** A call's arguments as an object: the model writes them as a JSON string, an empty one for none. */
export function parseToolArguments(args: string): Record<string, unknown> {
	const trimmed = args.trim();

	if (trimmed === '') return {};

	// fork: the model reads the error next to a call without arguments
	const parsed = parseJsonObject(trimmed);

	if (!parsed) throw new Error(TOOL_ARGUMENTS_CUT_ERROR);

	return parsed;
}

/** The object that the text holds, or null when it is cut off or not an object. */
function parseJsonObject(text: string): Record<string, unknown> | null {
	try {
		const parsed: unknown = JSON.parse(text);

		return parsed && typeof parsed === 'object' && !Array.isArray(parsed)
			? (parsed as Record<string, unknown>)
			: null;
	} catch {
		return null;
	}
}
