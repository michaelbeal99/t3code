import * as Schema from "effect/Schema";

import { readLocalStorageValue, useLocalStorage } from "../hooks/useLocalStorage";

const KEY = "t3code:personal-voice-snippets:v1";
const Settings = Schema.Struct({
  enabled: Schema.Boolean,
  snippets: Schema.Array(
    Schema.Struct({ id: Schema.String, trigger: Schema.String, expansion: Schema.String }),
  ),
});
const defaults: typeof Settings.Type = { enabled: false, snippets: [] };

export function useVoiceSnippets() {
  return useLocalStorage(KEY, defaults, Settings);
}

export function normalizeVoiceTrigger(text: string): string {
  return text
    .normalize("NFKC")
    .toLowerCase()
    .trim()
    .replace(/[.!?。！？]+$/u, "")
    .trimEnd()
    .replace(/\s+/gu, " ");
}

export function readVoiceSnippet(transcript: string): string | undefined {
  const settings = readLocalStorageValue(KEY, defaults, Settings);
  if (!settings.enabled) return undefined;
  const trigger = normalizeVoiceTrigger(transcript);
  if (!trigger) return undefined;
  const matches = settings.snippets.filter(
    (snippet) => normalizeVoiceTrigger(snippet.trigger) === trigger && snippet.expansion.trim(),
  );
  return matches.length === 1 ? matches[0]?.expansion : undefined;
}

export function containsVoiceSnippet(text: string): boolean {
  return readLocalStorageValue(KEY, defaults, Settings).snippets.some(({ expansion }) => {
    const inserted = expansion.trim();
    return inserted.length > 0 && text.includes(inserted);
  });
}
