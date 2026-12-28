import { uuid } from './uuid';
import { CLIENT_ID_LOCALSTORAGE_KEY, HEADERS } from '#lib/constants/index.ts';
import { settingsStore } from '#lib/stores/settings/index.svelte.ts';

let clientId = '';

/** A random id of this browser, so the server can say which requests are its own */
function getClientId(): string {
	if (clientId) return clientId;

	try {
		clientId = localStorage.getItem(CLIENT_ID_LOCALSTORAGE_KEY) ?? '';

		if (!clientId) {
			clientId = uuid();
			localStorage.setItem(CLIENT_ID_LOCALSTORAGE_KEY, clientId);
		}
	} catch {
		// no storage: an id for this page only
		clientId ||= uuid();
	}

	return clientId;
}

/**
 * Says who sends a request that uses the model, for the server's activity list. The name is the
 * one in the settings; without it the server makes a label from the User-Agent.
 */
export function getClientHeaders(): Record<string, string> {
	const headers: Record<string, string> = { [HEADERS.X_CLIENT_ID_HEADER]: getClientId() };
	const name = settingsStore.config.clientName?.toString().trim();

	if (name) {
		try {
			// a header takes ASCII only, the server decodes it
			headers[HEADERS.X_CLIENT_NAME_HEADER] = encodeURIComponent(name);
		} catch {
			// half an emoji can not be encoded: go without a name
		}
	}

	return headers;
}
