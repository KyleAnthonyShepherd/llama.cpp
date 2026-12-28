/** What the server does for one request */
export type ServerActivityState = 'waiting' | 'reading' | 'writing' | 'paused' | 'listening';

/** One open request of `GET /activity`, the oldest first */
export interface ServerActivityRequest {
	id: number;
	/** the name the client gave, or a label the server made from its User-Agent */
	client: string;
	/** sent by this browser */
	mine: boolean;
	kind: string;
	state: ServerActivityState;
	age_ms: number;
	prompt: { done: number; total: number };
	generated: number;
	/** the token limit, null for none */
	max: number | null;
	/** earlier requests still open, only while waiting */
	ahead?: number;
}

export interface ServerActivityLease {
	holder: string;
	held_ms: number;
	expires_in_ms: number;
}

export interface ServerActivity {
	busy: boolean;
	slots: number;
	requests: ServerActivityRequest[];
	lease: ServerActivityLease | null;
	last: { client: string; mine: boolean; kind: string; ended_ms_ago: number } | null;
}
