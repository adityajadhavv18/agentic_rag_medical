/**
 * Once per app load, after login: POST /warmup (silently starts the GPU booting) and POST /daily-quote
 * (200 -> show the quote card, 204 -> nothing new; the backend decides the 12-hour rule).
 *
 * The last quote received is remembered (localStorage), so the 💡 button in the top bar can bring the card
 * back at any time, even after a 204. A browser with none saved (second device, private window) asks for today's
 * quote instead: the 💡 appears, the card stays closed.
 */
import { useEffect, useSyncExternalStore } from "react";
import * as api from "@/api";
import type { Quote } from "@/types";

const QUOTE_KEY = "mbbs.lastQuote";

interface QuoteState {
  quote: Quote | null;
  visible: boolean;
}

let started = false;
let state: QuoteState = { quote: readSaved(), visible: false };
const listeners = new Set<() => void>();

function readSaved(): Quote | null {
  try {
    const q = JSON.parse(localStorage.getItem(QUOTE_KEY) ?? "null") as Quote | null;
    return q && typeof q.quote === "string" && typeof q.author === "string" ? q : null;
  } catch {
    return null;
  }
}

function set(next: QuoteState) {
  state = next;
  listeners.forEach((l) => l());
}

export function useStartup(enabled: boolean) {
  useEffect(() => {
    if (!enabled || started) return;
    started = true;
    api.warmup().catch(() => {});
    api
      .getDailyQuote()
      .then(async (due) => {
        if (!due && state.quote) return; // 204: nothing new; the saved quote stays available behind the 💡 button
        const q = due ?? (await api.getTodaysQuote());
        if (!q) return;
        localStorage.setItem(QUOTE_KEY, JSON.stringify(q));
        set({ quote: q, visible: !!due });
      })
      .catch(() => {});
  }, [enabled]);
}

export interface QuoteControls {
  quote: Quote | null;
  visible: boolean;
  show: () => void;
  hide: () => void;
  toggle: () => void;
}

export function useQuote(): QuoteControls {
  const s = useSyncExternalStore(
    (l) => {
      listeners.add(l);
      return () => listeners.delete(l);
    },
    () => state,
  );
  return {
    quote: s.quote,
    visible: s.visible && !!s.quote,
    show: () => set({ ...state, visible: true }),
    hide: () => set({ ...state, visible: false }),
    toggle: () => set({ ...state, visible: !state.visible }),
  };
}

/** A new login in the same tab gets its own warmup + quote check. */
export function resetStartup() {
  started = false;
  set({ quote: readSaved(), visible: false });
}
