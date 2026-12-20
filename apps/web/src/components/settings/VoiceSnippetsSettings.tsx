import { useState } from "react";
import { useGT } from "gt-react";

import { randomUUID } from "../../lib/utils";
import { normalizeVoiceTrigger, useVoiceSnippets } from "../../speech/voiceSnippets";
import { Button } from "../ui/button";
import { Input } from "../ui/input";
import { Switch } from "../ui/switch";
import { Textarea } from "../ui/textarea";
import { SettingsRow, SettingsSection } from "./settingsLayout";

export function VoiceSnippetsSettings() {
  const gt = useGT();
  const [settings, update] = useVoiceSnippets();
  const [editing, setEditing] = useState<string | null>(null);
  const [trigger, setTrigger] = useState("");
  const [expansion, setExpansion] = useState("");
  const normalized = normalizeVoiceTrigger(trigger);
  const duplicate = settings.snippets.some(
    (snippet) => snippet.id !== editing && normalizeVoiceTrigger(snippet.trigger) === normalized,
  );

  function edit(id: string | null, nextTrigger = "", nextExpansion = "") {
    setEditing(id);
    setTrigger(nextTrigger);
    setExpansion(nextExpansion);
  }

  return (
    <SettingsSection id="personal-voice-snippets" title={gt`Personal voice snippets`}>
      <SettingsRow
        title={gt`Expand spoken phrases`}
        description={gt`Stored in this browser. Say a trigger phrase by itself to insert its text into the composer for review.`}
        control={
          <Switch
            aria-label={gt`Expand spoken phrases`}
            checked={settings.enabled}
            onCheckedChange={(enabled) => update((current) => ({ ...current, enabled }))}
          />
        }
      />
      <div className="flex flex-col gap-3 px-4 py-3">
        {settings.snippets.map((snippet) => (
          <div key={snippet.id} className="flex flex-wrap items-center gap-2">
            <span className="min-w-0 flex-1 break-words">{snippet.trigger}</span>
            <Button
              type="button"
              variant="outline"
              onClick={() => edit(snippet.id, snippet.trigger, snippet.expansion)}
            >
              {gt`Edit`}
            </Button>
            <Button
              type="button"
              variant="outline"
              onClick={() => {
                update((current) => ({
                  ...current,
                  snippets: current.snippets.filter(({ id }) => id !== snippet.id),
                }));
                if (editing === snippet.id) edit(null);
              }}
            >
              {gt`Remove`}
            </Button>
          </div>
        ))}
        <form
          className="flex flex-col gap-3"
          onSubmit={(event) => {
            event.preventDefault();
            if (!normalized || duplicate || !expansion.trim()) return;
            const snippet = { id: editing ?? randomUUID(), trigger: trigger.trim(), expansion };
            update((current) => {
              if (
                current.snippets.some(
                  (item) =>
                    item.id !== editing && normalizeVoiceTrigger(item.trigger) === normalized,
                )
              )
                return current;
              return {
                ...current,
                snippets:
                  editing === null
                    ? [...current.snippets, snippet]
                    : current.snippets.map((item) => (item.id === editing ? snippet : item)),
              };
            });
            edit(null);
          }}
        >
          <label className="grid gap-1">
            {gt`Trigger phrase`}
            <Input value={trigger} onChange={(event) => setTrigger(event.target.value)} />
          </label>
          <label className="grid gap-1">
            {gt`Expansion text`}
            <Textarea value={expansion} onChange={(event) => setExpansion(event.target.value)} />
          </label>
          {duplicate ? <p role="alert">{gt`That trigger phrase is already in use.`}</p> : null}
          <div className="flex gap-2">
            <Button type="submit" disabled={!normalized || duplicate || !expansion.trim()}>
              {editing === null ? gt`Add snippet` : gt`Save snippet`}
            </Button>
            {editing !== null ? (
              <Button type="button" variant="outline" onClick={() => edit(null)}>
                {gt`Cancel`}
              </Button>
            ) : null}
          </div>
        </form>
      </div>
    </SettingsSection>
  );
}
