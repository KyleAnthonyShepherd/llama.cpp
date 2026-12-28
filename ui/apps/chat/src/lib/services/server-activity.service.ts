/**
 * ServerActivityService - Who uses the server now, from llama-server's `GET /activity`
 *
 * A route of this fork: other servers answer 404. No reactive state; consumed by
 * serverActivityStore.
 */

import { API_ACTIVITY } from '#lib/constants/index.ts';
import type { ServerActivity } from '#lib/types/index.ts';
import { apiFetch } from '#lib/utils/api-fetch.ts';
import { getClientHeaders } from '#lib/utils/client-headers.ts';

export class ServerActivityService {
	static fetch(signal?: AbortSignal): Promise<ServerActivity> {
		return apiFetch<ServerActivity>(API_ACTIVITY, {
			authOnly: true,
			headers: getClientHeaders(),
			signal
		});
	}
}
