/**
 * What's typed in the composer, per conversation ("new" = the new-chat page). Kept outside React so
 * switching chats keeps each draft, and Stop can put the question back into the composer.
 */
import { useCallback, useSyncExternalStore } from "react";

export const NEW_CHAT_KEY = "new";

const drafts = new Map<string, string>();
const listeners = new Set<() => void>();

function subscribe(listener: () => void) {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

export function getDraft(key: string): string {
  return drafts.get(key) ?? "";
}

export function setDraft(key: string, text: string) {
  if (text) drafts.set(key, text);
  else drafts.delete(key);
  listeners.forEach((l) => l());
}

export function useDraft(key: string): [string, (text: string) => void] {
  const text = useSyncExternalStore(subscribe, () => getDraft(key));
  const set = useCallback((t: string) => setDraft(key, t), [key]);
  return [text, set];
}
