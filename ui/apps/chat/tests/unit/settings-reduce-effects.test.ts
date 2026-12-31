// "Reduce effects" is off unless chosen, and is a checkbox the settings show.

import {
	SETTING_CONFIG_DEFAULT,
	SETTINGS_CHAT_SECTIONS,
	SETTINGS_KEYS
} from '#lib/constants/index.ts';
import { SettingsFieldType } from '#lib/enums/index.ts';
import { expect, it } from 'vitest';

it('has a "Reduce effects" checkbox that ships off', () => {
	const field = SETTINGS_CHAT_SECTIONS.flatMap((section) => section.fields ?? []).find(
		(f) => f.key === SETTINGS_KEYS.REDUCE_EFFECTS
	);

	expect(field?.type).toBe(SettingsFieldType.CHECKBOX);
	expect(SETTING_CONFIG_DEFAULT[SETTINGS_KEYS.REDUCE_EFFECTS]).toBe(false);
});
