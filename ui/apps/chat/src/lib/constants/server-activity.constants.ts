/** Who uses the server now (llama-server `GET /activity`, a route of this fork) */
export const API_ACTIVITY = '/activity';

// how often the list is read: while the server works, while it is idle, and how soon after a
// reply starts, when its request has just reached the server
export const SERVER_ACTIVITY_BUSY_POLL_MS = 2000;
export const SERVER_ACTIVITY_IDLE_POLL_MS = 10_000;
export const SERVER_ACTIVITY_START_POLL_MS = 400;

/** Names for people of the programs that borrow the GPU; a holder is matched by how it starts */
export const GPU_LEASE_HOLDER_NAMES: readonly (readonly [string, string])[] = [
	['wisp-asr', 'Moonshine'],
	['toolbag-moss', 'MOSS-Image'],
	['toolbag-sam3', 'SAM3'],
	['toolbag-recon', 'COLMAP'],
	['recon:', 'COLMAP']
];

export const SERVER_ACTIVITY_TITLE = 'Using the server now';
export const SERVER_ACTIVITY_BUSY_PREFIX = 'Busy: ';
export const SERVER_ACTIVITY_YOU = 'You';
export const SERVER_ACTIVITY_YOUR_OTHER_CHAT = 'your other chat';
export const SERVER_ACTIVITY_NOTE = 'Messages are answered in turn. You can send yours now.';
