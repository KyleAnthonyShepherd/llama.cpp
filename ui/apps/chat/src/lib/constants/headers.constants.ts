/** HTTP header handling for API and MCP requests. */
export const HEADERS = {
	/** Canonical casing for the Authorization header (RFC 7235) */
	AUTHORIZATION: 'Authorization',
	/** Bearer scheme prefix used for Authorization headers (RFC 6750) */
	BEARER: 'Bearer ',
	/** Content-Type HTTP header name */
	CONTENT_TYPE: 'Content-Type',

	/** fork: a random id of this browser, so the server can tell it which requests are its own */
	X_CLIENT_ID_HEADER: 'X-Client-Id',

	/** fork: who sends the request, percent-encoded, for the list of who uses the server */
	X_CLIENT_NAME_HEADER: 'X-Client-Name',

	/** Header carrying the stream-session identity (conversation id, optionally with a model suffix) */
	X_CONVERSATION_ID_HEADER: 'X-Conversation-Id',

	/** Header asking the server to encode a tool's output differently, e.g. read_file returning base64. */
	X_RESP_TYPE_HEADER: 'x-resp-type',

	/** fork: id of one streamed request, so a client that comes back knows its own reply from an older one */
	X_STREAM_REQUEST_ID_HEADER: 'X-Stream-Request-Id',

	/** Header carrying the working directory a tool call runs in; the model cannot override it */
	X_TOOL_CWD_HEADER: 'x-tool-cwd'
};

/** `X_RESP_TYPE_HEADER` value that makes read_file return raw bytes as base64 instead of text. */
export const RESP_TYPE_BASE64 = 'base64';
