/**
 * Live answer runs, one per conversation, kept outside React so a run survives navigation
 * (new chat -> /chat/:id) and the sidebar can tell which chats are working.
 *
 * Backend rules mirrored here:
 * - Stop = abort the fetch. The backend rolls back the user message (or the clarify picks), so the run is
 *   simply dropped and the question goes back into the composer.
 * - `error` event (or the connection dropping): also rolled back. The run stays as an error card whose
 *   "Try again" resends the same text (or the same picks).
 * - `final`: the turn is written into the cached conversation, then the server copy is refetched.
 */
import { useSyncExternalStore } from "react";
import type { QueryClient } from "@tanstack/react-query";
import { toast } from "sonner";
import * as api from "@/api";
import { setDraft } from "@/lib/drafts";
import type { AssistantTurn, ClarifyAnswer, Conversation, ConversationDetail, Message, StreamEvent } from "@/types";

export interface StepRow {
  node: string;
  label: string;
  status: "running" | "done";
  detail?: string | null;
  ms?: number | null;
}

interface RunBase {
  conversationId: string;
  status: "running" | "error";
  steps: StepRow[];
  /** The answer as it's being written ("" until the first piece arrives; cleared on each new attempt). */
  draft: string;
  error?: string;
  /** Time of the last step/final/error event (pings never touch it): drives the 8 s "waking up" hint. */
  lastEventAt: number;
  startedAt: number;
  controller: AbortController;
}
export interface MessageRun extends RunBase {
  kind: "message";
  text: string;
}
export interface ClarifyRun extends RunBase {
  kind: "clarify";
  cardId: string;
  answers: ClarifyAnswer[];
}
export type Run = MessageRun | ClarifyRun;

const runs = new Map<string, Run>();
const listeners = new Set<() => void>();

function subscribe(listener: () => void) {
  listeners.add(listener);
  return () => listeners.delete(listener);
}
function notify() {
  listeners.forEach((l) => l());
}
function put(run: Run) {
  runs.set(run.conversationId, run);
  notify();
}
function drop(conversationId: string, run: Run) {
  if (runs.get(conversationId) === run || runs.get(conversationId)?.controller === run.controller) {
    runs.delete(conversationId);
    notify();
  }
}
function update(conversationId: string, controller: AbortController, change: (r: Run) => Run) {
  const current = runs.get(conversationId);
  if (!current || current.controller !== controller) return; // a newer run replaced it
  put(change(current));
}

export function useRun(conversationId: string | undefined): Run | undefined {
  return useSyncExternalStore(subscribe, () => (conversationId ? runs.get(conversationId) : undefined));
}

/** True while any conversation has a run in progress (used by the sidebar dots). */
export function useRunningIds(): string {
  return useSyncExternalStore(subscribe, () =>
    [...runs.values()]
      .filter((r) => r.status === "running")
      .map((r) => r.conversationId)
      .join(","),
  );
}

export function stopRun(conversationId: string) {
  runs.get(conversationId)?.controller.abort();
}

/** Forget an error card (e.g. the user dismissed it). */
export function clearRun(conversationId: string) {
  const r = runs.get(conversationId);
  if (r && r.status !== "running") {
    runs.delete(conversationId);
    notify();
  }
}

// ---------- events ----------

/*
 * Answer text arrives a few characters at a time. Re-rendering the thread for every piece would be wasteful, so
 * pieces are gathered and applied about 25 times a second (smooth to the eye, light on the page).
 */
const pending = new Map<string, { controller: AbortController; text: string; timer: ReturnType<typeof setTimeout> }>();
const DELTA_MS = 40;

function bufferDelta(id: string, controller: AbortController, text: string) {
  const p = pending.get(id);
  if (p && p.controller === controller) {
    p.text += text;
    return;
  }
  if (p) clearTimeout(p.timer);
  pending.set(id, { controller, text, timer: setTimeout(() => flushDelta(id, controller), DELTA_MS) });
}

function flushDelta(id: string, controller: AbortController) {
  const p = pending.get(id);
  if (!p || p.controller !== controller) return;
  clearTimeout(p.timer);
  pending.delete(id);
  update(id, controller, (r) => applyEvent(r, { type: "delta", text: p.text }));
}

function applyEvent(r: Run, ev: StreamEvent): Run {
  const now = Date.now();
  if (ev.type === "step") {
    const { status, node, label, detail, ms } = ev.step;
    const steps = [...r.steps];
    if (status === "done") {
      // finish the latest running row of this node (a node can appear twice, e.g. router after merge)
      let i = -1;
      for (let k = steps.length - 1; k >= 0; k--) {
        if (steps[k].node === node && steps[k].status === "running") {
          i = k;
          break;
        }
      }
      const row: StepRow = { node, label, status, detail, ms };
      if (i === -1) steps.push(row);
      else steps[i] = row;
    } else {
      steps.push({ node, label, status });
    }
    return { ...r, steps, lastEventAt: now };
  }
  if (ev.type === "delta") return { ...r, draft: r.draft + ev.text, lastEventAt: now };
  if (ev.type === "reset") return { ...r, draft: "", lastEventAt: now };
  if (ev.type === "error") return { ...r, status: "error", error: ev.message, lastEventAt: now };
  return { ...r, lastEventAt: now };
}

function readable(err: unknown): string {
  return err instanceof api.ApiError ? err.detail : "Something went wrong while answering. Please try again.";
}

function assistantMessage(turn: AssistantTurn): Message {
  return {
    id: turn.message_id,
    role: "assistant",
    created_at: new Date().toISOString(),
    text: null,
    turn,
    feedback: null,
    clarify_answers: null,
    web_results: null,
  };
}

/** Write the finished turn into the cached conversation (no flicker), then refetch the server copy. */
function commitFinal(qc: QueryClient, run: Run, turn: AssistantTurn) {
  const id = run.conversationId;
  qc.setQueryData<ConversationDetail>(["conversation", id], (d) => {
    if (!d) return d;
    let messages = d.messages;
    if (run.kind === "message") {
      const last = messages.at(-1);
      const already = last?.role === "user" && last.text === run.text;
      if (!already) {
        messages = [
          ...messages,
          {
            id: `local-${run.startedAt}`,
            role: "user",
            created_at: new Date(run.startedAt).toISOString(),
            text: run.text,
            turn: null,
            feedback: null,
            clarify_answers: null,
            web_results: null,
          },
        ];
      }
    } else {
      messages = messages.map((m) => (m.id === run.cardId ? { ...m, clarify_answers: run.answers } : m));
    }
    return {
      ...d,
      messages: [...messages, assistantMessage(turn)],
      busy: false,
      awaiting_clarify: turn.kind === "clarify",
    };
  });
  qc.setQueryData<Conversation[]>(["conversations"], (list) => {
    if (!list) return list;
    const now = new Date().toISOString();
    const me = list.find((c) => c.id === id);
    return me ? [{ ...me, updated_at: now }, ...list.filter((c) => c.id !== id)] : list;
  });
  void qc.invalidateQueries({ queryKey: ["conversation", id] });
  void qc.invalidateQueries({ queryKey: ["conversations"] });
}

async function runStream(qc: QueryClient, run: Run, send: (opts: api.StreamOptions) => Promise<void>, restore: () => void) {
  const id = run.conversationId;
  const { controller } = run;
  put(run);
  const got: { turn?: AssistantTurn } = {}; // set inside the event callback
  try {
    await send({
      signal: controller.signal,
      onEvent: (ev) => {
        if (ev.type === "final") got.turn = ev.turn;
        else if (ev.type === "delta") bufferDelta(id, controller, ev.text);
        else {
          flushDelta(id, controller); // keep order: text before the next step / reset / error
          update(id, controller, (r) => applyEvent(r, ev));
        }
      },
    });
    if (got.turn) {
      const latest = runs.get(id) ?? run;
      commitFinal(qc, latest, got.turn);
      drop(id, latest);
    }
  } catch (err) {
    if (api.isAbort(err)) {
      // Stop: the backend rolls back; put the question (or picks) back and resync.
      drop(id, run);
      restore();
      void qc.invalidateQueries({ queryKey: ["conversation", id] });
      return;
    }
    if (err instanceof api.ApiError && err.status !== 0) {
      // Refused before the stream started (409 busy / clarify pending, 422, 404): nothing to roll back.
      drop(id, run);
      restore();
      toast.error(err.detail);
      void qc.invalidateQueries({ queryKey: ["conversation", id] });
      return;
    }
    // The connection dropped mid-answer: the backend rolled back. Show the error card.
    update(id, controller, (r) => ({ ...r, status: "error", error: readable(err), lastEventAt: Date.now() }));
  }
}

/** Ask a question in an existing conversation. */
export function startMessage(qc: QueryClient, conversationId: string, text: string) {
  stopRun(conversationId);
  const now = Date.now();
  const run: MessageRun = {
    kind: "message",
    conversationId,
    text,
    status: "running",
    steps: [],
    draft: "",
    lastEventAt: now,
    startedAt: now,
    controller: new AbortController(),
  };
  void runStream(
    qc,
    run,
    (opts) => api.sendMessage(conversationId, text, opts),
    () => setDraft(conversationId, text),
  );
}

/** Submit the picks on a pending clarify card. */
export function startClarify(qc: QueryClient, conversationId: string, cardId: string, answers: ClarifyAnswer[]) {
  stopRun(conversationId);
  const now = Date.now();
  const run: ClarifyRun = {
    kind: "clarify",
    conversationId,
    cardId,
    answers,
    status: "running",
    steps: [],
    draft: "",
    lastEventAt: now,
    startedAt: now,
    controller: new AbortController(),
  };
  void runStream(qc, run, (opts) => api.answerClarify(conversationId, answers, opts), () => {});
}

/** "Try again" on an error card: same text, or the same picks. */
export function retryRun(qc: QueryClient, run: Run) {
  if (run.kind === "message") startMessage(qc, run.conversationId, run.text);
  else startClarify(qc, run.conversationId, run.cardId, run.answers);
}

/** Same rule as the backend: first message becomes the title (60 chars, cut at a word). */
export function titleFrom(text: string): string {
  const t = text.split(/\s+/).filter(Boolean).join(" ");
  return t.length <= 60 ? t : t.slice(0, 60).replace(/\s+\S*$/, "") + "…";
}
