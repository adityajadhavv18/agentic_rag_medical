/**
 * A fake backend that runs in the browser (mock mode only). `mockFetch` takes the same arguments as fetch and
 * returns real Response objects (JSON, 204s, error codes, and an SSE text stream), so api.ts runs unchanged.
 *
 * It follows the backend's rules: one run at a time per conversation (409), a pending clarify card blocks new
 * questions (409), Stop or an error rolls back the user message (or the clarify picks), titles come from
 * the first message. Data is kept in localStorage so it survives reloads; resetMockDb() starts over.
 *
 * What to type to see each reply:
 *   measles / epistaxis / hanging / trachoma / glaucoma / CSOM -> answer (vitamin A -> answer from two books)
 *   "what about complications?" after measles -> follow-up with "Answering: ..." (rewritten question)
 *   hi / hello / thanks -> greeting      cricket / movie / weather -> refusal
 *   discharge (or any 1-2 words) -> clarify card      anything else -> "I don't know" (after a careful re-search)
 *   ...error... -> error event           ...slow... -> 12 s of silence (pings only) to show "Waking up the server"
 *   web search on a question containing "offline" -> 503
 * Demo login: demo@example.com / demo12345
 */
import type { AssistantTurn, Citation, ClarifyAnswer, ClarifyQuestion, Message, Step, StepEvent } from "../types";
import { isMoreDetailRequest } from "../lib/more-detail";
import {
  ANSWERS,
  BOOK_TITLES,
  CLARIFY_FIRST,
  DISCHARGE_QUESTIONS,
  ERROR_TEXT,
  FOLLOW_UP_RE,
  GREETING_RE,
  GREETING_TEXT,
  IDK_TEXT,
  MOCK_BOOKS,
  QUOTES,
  REFUSAL_RE,
  REFUSAL_TEXT,
  SUBJECT_QUESTIONS,
  WEB_UNAVAILABLE,
  mockWebSearch,
  type AnswerScript,
} from "./data";

// ---------- storage ----------

interface MockConversation {
  id: string;
  owner: string;
  title: string;
  updated_at: string;
  messages: Message[];
}

interface MockDb {
  users: Record<string, { password: string }>;
  tokens: Record<string, string>; // token -> email
  conversations: MockConversation[];
  feedbackComments: Record<string, string>;
  warm: boolean;
  /** Seeded conversation that looks "busy" for a few seconds after load (the "Finishing up…" path). */
  busyDemo?: string;
}

const DB_KEY = "mbbs.mock.db.v1";
const DEMO_EMAIL = "demo@example.com";
const DEMO_PASSWORD = "demo12345";
const NEW_CHAT = "New chat";
const TITLE_CHARS = 60;
const BUSY_DEMO_MS = 9000;

const id = () => crypto.randomUUID();
const ago = (minutes: number) => new Date(Date.now() - minutes * 60_000).toISOString();

// Created at the bottom of the file, once everything they use is defined.
let db: MockDb;
let busy: Set<string>; // conversations with a run in progress (in memory, like the backend)

function load(): MockDb {
  try {
    const raw = localStorage.getItem(DB_KEY);
    if (raw) return JSON.parse(raw) as MockDb;
  } catch {
    // broken storage: start over
  }
  const fresh = seed();
  localStorage.setItem(DB_KEY, JSON.stringify(fresh));
  return fresh;
}

function save() {
  localStorage.setItem(DB_KEY, JSON.stringify(db));
}

/** Wipe the mock data and start from the demo seed (also logs everyone out). */
export function resetMockDb() {
  localStorage.removeItem(DB_KEY);
  db = load();
  busy.clear();
  startBusyDemo();
}

function startBusyDemo() {
  const convId = db.busyDemo;
  if (!convId) return;
  busy.add(convId);
  setTimeout(() => {
    const conv = db.conversations.find((c) => c.id === convId);
    const script = findAnswer(conv?.messages.at(-1)?.text ?? "");
    if (conv && script) {
      const turn = answerTurn(script, cannedSteps("answer", script.citations));
      conv.messages.push(assistantMessage(turn));
      conv.updated_at = new Date().toISOString();
    }
    db.busyDemo = undefined;
    busy.delete(convId);
    save();
  }, BUSY_DEMO_MS);
}

// ---------- canned turns ----------

const LABELS: Record<string, string> = {
  rewrite: "Reading your message",
  router: "Understanding your question",
  retrieve: "Searching the textbooks",
  answer: "Writing the answer",
  crag: "Not found yet, searching again more carefully",
  peek: "Looking at related topics in the books",
  clarify: "Preparing a few questions for you",
  merge: "Putting your choices together",
};

/** "5 passages from Dhingra ENT" / "5 passages from Park's ... and Khurana Ophthalmology" (backend wording). */
function passages(citations: Omit<Citation, "n">[]): string {
  const books = [...new Set(citations.map((c) => BOOK_TITLES[c.book]))];
  if (!books.length) books.push(BOOK_TITLES.park_psm);
  const list = books.length === 1 ? books[0] : `${books.slice(0, -1).join(", ")} and ${books.at(-1)}`;
  return `5 passages from ${list}`;
}

interface PlannedStep {
  node: string;
  wait: number; // mock delay in ms
  detail?: string | null;
}

type Plan = "answer" | "idk" | "clarify" | "short" | "merge-answer" | "merge-idk";

function plan(kind: Plan, citations: Omit<Citation, "n">[] = [], questions = 0): PlannedStep[] {
  const head: PlannedStep[] = [
    { node: "rewrite", wait: 500 },
    { node: "router", wait: 900 },
  ];
  const search: PlannedStep[] = [
    { node: "retrieve", wait: 2200, detail: passages(citations) },
    { node: "answer", wait: 2400 },
  ];
  switch (kind) {
    case "answer":
      return [...head, ...search];
    case "idk":
      return [...head, ...search, { node: "crag", wait: 2500, detail: passages([]) }];
    case "clarify":
      return [
        ...head,
        { node: "peek", wait: 900 },
        { node: "clarify", wait: 1300, detail: `${questions} question${questions === 1 ? "" : "s"}` },
      ];
    case "short":
      return head;
    case "merge-answer":
      return [{ node: "merge", wait: 1000 }, { node: "router", wait: 800 }, ...search];
    case "merge-idk":
      return [{ node: "merge", wait: 1000 }, { node: "router", wait: 800 }, ...search, { node: "crag", wait: 2000, detail: passages([]) }];
  }
}

/** Finished steps with plausible timings, for seeded messages. */
function cannedSteps(kind: Plan, citations: Omit<Citation, "n">[] = [], questions = 0): Step[] {
  return plan(kind, citations, questions).map((s) => ({
    node: s.node,
    label: LABELS[s.node],
    detail: s.detail ?? null,
    ms: s.wait * 2 + 137,
  }));
}

function answerTurn(script: AnswerScript, steps: Step[], rewritten?: string | null): AssistantTurn {
  return {
    kind: "answer",
    message_id: id(),
    text: script.text,
    citations: script.citations.map((c, i) => ({ ...c, n: i + 1 })),
    steps,
    rewritten_question: rewritten ?? null,
  };
}

function assistantMessage(turn: AssistantTurn, created_at = new Date().toISOString()): Message {
  return {
    id: turn.message_id,
    role: "assistant",
    created_at,
    text: null,
    turn,
    feedback: null,
    clarify_answers: null,
    web_results: null,
  };
}

function userMessage(text: string, created_at = new Date().toISOString()): Message {
  return { id: id(), role: "user", created_at, text, turn: null, feedback: null, clarify_answers: null, web_results: null };
}

function findAnswer(question: string): AnswerScript | null {
  const q = question.toLowerCase();
  return ANSWERS.find((a) => a.match.test(q))?.script ?? null;
}

/** Topic of the last answer in the conversation, for follow-ups. */
function lastTopic(conv: MockConversation): string | null {
  for (let i = conv.messages.length - 1; i >= 0; i--) {
    const t = conv.messages[i].turn;
    if (t?.kind === "answer") {
      const asked = t.rewritten_question ?? conv.messages[i - 1]?.text ?? "";
      return findAnswer(asked)?.topic ?? null;
    }
  }
  return null;
}

/** "What about complications?" + topic "measles" -> "What are the complications of measles?" */
function rewriteFollowUp(text: string, topic: string): string {
  const rest = text
    .replace(FOLLOW_UP_RE, "")
    .replace(/[?.!]+$/, "")
    .replace(/^(the|its|their)\s+/i, "")
    .trim();
  return rest ? `What are the ${rest} of ${topic}?` : `Tell me more about ${topic}.`;
}

// ---------- the seed ----------

function seed(): MockDb {
  const conversations: MockConversation[] = [];
  const add = (title: string, minutesAgo: number, messages: Message[]) => {
    const conv = { id: id(), owner: DEMO_EMAIL, title, updated_at: ago(minutesAgo), messages };
    conversations.push(conv);
    return conv;
  };

  // Today: answer with feedback + saved web results, then a rewritten follow-up.
  const measles = findAnswer("measles")!;
  const complications = findAnswer("complications of measles")!;
  const a1 = assistantMessage(answerTurn(measles, cannedSteps("answer", measles.citations)), ago(42));
  a1.feedback = "up";
  a1.web_results = mockWebSearch("What is the incubation period of measles?");
  add("What is the incubation period of measles?", 40, [
    userMessage("What is the incubation period of measles?", ago(43)),
    a1,
    userMessage("What about complications?", ago(41)),
    assistantMessage(
      answerTurn(complications, cannedSteps("answer", complications.citations), "What are the complications of measles?"),
      ago(40),
    ),
  ]);

  // Today: clarify card already answered, then the answer.
  const csom = findAnswer("ear discharge")!;
  const card: AssistantTurn = { kind: "clarify", message_id: id(), questions: DISCHARGE_QUESTIONS, steps: cannedSteps("clarify", [], 2) };
  const cardMsg = assistantMessage(card, ago(94));
  cardMsg.clarify_answers = [
    { question_id: 1, selected: ["Ear"], other: null },
    { question_id: 2, selected: ["Types"], other: null },
  ];
  add("discharge", 92, [
    userMessage("discharge", ago(95)),
    cardMsg,
    assistantMessage(answerTurn(csom, cannedSteps("merge-answer", csom.citations), "What are the types of ear discharge?"), ago(92)),
  ]);

  // Today, busy for a few seconds after load: "Finishing up…"
  const busyConv = add("What are the types of CSOM?", 1, [userMessage("What are the types of CSOM?", ago(1))]);

  // 2 days ago: a clarify card still waiting (composer locked).
  const pending: AssistantTurn = { kind: "clarify", message_id: id(), questions: SUBJECT_QUESTIONS, steps: cannedSteps("clarify", [], 1) };
  add("pain", 2 * 24 * 60, [userMessage("pain", ago(2 * 24 * 60 + 1)), assistantMessage(pending, ago(2 * 24 * 60))]);

  // 3 days ago: greeting, refusal, "I don't know".
  const g: AssistantTurn = { kind: "greeting", message_id: id(), text: GREETING_TEXT, steps: cannedSteps("short") };
  const r: AssistantTurn = { kind: "refusal", message_id: id(), text: REFUSAL_TEXT, steps: cannedSteps("short") };
  const k: AssistantTurn = { kind: "idk", message_id: id(), text: IDK_TEXT, steps: cannedSteps("idk") };
  add("hi", 3 * 24 * 60, [
    userMessage("hi", ago(3 * 24 * 60 + 6)),
    assistantMessage(g, ago(3 * 24 * 60 + 5)),
    userMessage("Who won the IPL last year?", ago(3 * 24 * 60 + 4)),
    assistantMessage(r, ago(3 * 24 * 60 + 3)),
    userMessage("What is the latest WHO guideline on mpox vaccines?", ago(3 * 24 * 60 + 2)),
    assistantMessage(k, ago(3 * 24 * 60)),
  ]);

  // 20 days ago: a forensic answer.
  const hanging = findAnswer("hanging")!;
  add("How is a ligature mark in hanging different from strangulation?", 20 * 24 * 60, [
    userMessage("How is a ligature mark in hanging different from strangulation?", ago(20 * 24 * 60 + 1)),
    assistantMessage(answerTurn(hanging, cannedSteps("answer", hanging.citations)), ago(20 * 24 * 60)),
  ]);

  // 30 older chats (8-90 days ago) so the sidebar's paging (20 at a time) can be seen.
  const OLDER = [
    "What are the stages of trachoma?", "Define incidence and prevalence", "Causes of conductive deafness",
    "What is rigor mortis?", "Signs of vitamin A deficiency", "Management of acute angle-closure glaucoma",
    "What is the cold chain?", "Types of tympanic membrane perforation", "Postmortem lividity vs bruise",
    "What is herd immunity?", "Features of allergic rhinitis", "What is a dangerous injury?",
    "Screening tests for diabetes", "Symptoms of cataract", "Complications of tonsillectomy",
    "What is a cadaveric spasm?", "Measures of central tendency", "What is a chalazion?",
    "Causes of hoarseness of voice", "Age estimation from teeth", "National Leprosy Eradication Programme",
    "Treatment of retinal detachment", "What is Meniere's disease?", "Organophosphate poisoning signs",
    "Sources of air pollution", "What is keratoconus?", "Indications for tracheostomy",
    "What is adipocere?", "Iodine deficiency disorders", "What is presbyopia?",
  ];
  OLDER.forEach((q, i) => {
    const minutes = (8 + i * 2.8) * 24 * 60;
    const k: AssistantTurn = { kind: "idk", message_id: id(), text: IDK_TEXT, steps: cannedSteps("idk") };
    add(q, minutes, [userMessage(q, ago(minutes + 1)), assistantMessage(k, ago(minutes))]);
  });

  return {
    users: { [DEMO_EMAIL]: { password: DEMO_PASSWORD } },
    tokens: {},
    conversations,
    feedbackComments: {},
    warm: false,
    busyDemo: busyConv.id,
  };
}

// ---------- HTTP helpers ----------

function json(status: number, data: unknown): Response {
  return new Response(JSON.stringify(data), { status, headers: { "Content-Type": "application/json" } });
}
const fail = (status: number, detail: unknown) => json(status, { detail });
const noContent = () => new Response(null, { status: 204 });
/** FastAPI-style 422: detail is a list of {loc, msg, type}. */
const invalid = (field: string, msg: string) => fail(422, [{ loc: ["body", field], msg, type: "value_error" }]);

function abortError() {
  return new DOMException("The operation was aborted.", "AbortError");
}

function sleep(ms: number, signal?: AbortSignal | null): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) return reject(abortError());
    const t = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(t);
      reject(abortError());
    };
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

const latency = () => 120 + Math.random() * 250;

// ---------- SSE ----------

interface Emitter {
  step(e: StepEvent): void;
  final(turn: AssistantTurn): void;
  error(message: string): void;
  /** Live answer text, like the backend's "reset" + "delta" events. */
  reset(): void;
  delta(text: string): void;
  ping(): void;
  wait(ms: number): Promise<void>;
}

/**
 * Builds an SSE Response. `run` writes events; `onStop` runs if the client aborts mid-stream (rollback),
 * `onEnd` always runs at the end (frees the conversation).
 */
function sse(run: (emit: Emitter) => Promise<void>, signal: AbortSignal | null | undefined, onStop: () => void, onEnd: () => void) {
  const enc = new TextEncoder();
  let closed = false;
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      const write = (text: string) => {
        if (!closed) controller.enqueue(enc.encode(text));
      };
      const event = (name: string, data: unknown) => write(`event: ${name}\ndata: ${JSON.stringify(data)}\n\n`);
      const emit: Emitter = {
        step: (e) => event("step", e),
        final: (t) => event("final", t),
        error: (message) => event("error", { message }),
        reset: () => event("reset", {}),
        delta: (text) => event("delta", { text }),
        ping: () => write(": ping\n\n"),
        wait: (ms) => sleep(ms, signal),
      };
      const onAbort = () => {
        if (closed) return;
        closed = true;
        onStop();
        controller.error(abortError());
      };
      signal?.addEventListener("abort", onAbort, { once: true });
      run(emit)
        .then(() => {
          if (!closed) {
            closed = true;
            controller.close();
          }
        })
        .catch(() => {
          // aborted: onAbort already handled it
        })
        .finally(() => {
          signal?.removeEventListener("abort", onAbort);
          onEnd();
        });
    },
    cancel() {
      closed = true; // the client stopped reading after `final`
    },
  });
  return new Response(body, { status: 200, headers: { "Content-Type": "text/event-stream" } });
}

/** Sends running -> done for each planned step; returns the finished steps for the turn. */
/** `answerText`: during the "answer" step, stream it a few words at a time (like the real backend). */
async function runSteps(emit: Emitter, steps: PlannedStep[], slowFirst = false, answerText?: string): Promise<Step[]> {
  const done: Step[] = [];
  for (const [i, s] of steps.entries()) {
    const label = LABELS[s.node];
    emit.step({ node: s.node, label, status: "running" });
    const t0 = performance.now();
    if (slowFirst && i === 0) {
      // Cold start: 12 s with only pings. Pings must NOT reset the UI's 8 s "waking up" timer.
      for (let k = 0; k < 4; k++) {
        await emit.wait(3000);
        emit.ping();
      }
    }
    if (s.node === "answer" && answerText) {
      emit.reset();
      for (const piece of answerText.match(/\S+\s*/g) ?? []) {
        emit.delta(piece);
        await emit.wait(28 + Math.random() * 40);
      }
    } else {
      await emit.wait(s.wait);
    }
    const step: Step = { node: s.node, label, detail: s.detail ?? null, ms: Math.round(performance.now() - t0) };
    emit.step({ ...step, status: "done" });
    done.push(step);
  }
  return done;
}

// ---------- the agent (fake) ----------

function pendingCard(conv: MockConversation): Message | undefined {
  return conv.messages.find((m) => m.turn?.kind === "clarify" && m.clarify_answers == null);
}

function titleFrom(text: string): string {
  const t = text.split(/\s+/).filter(Boolean).join(" ");
  return t.length <= TITLE_CHARS ? t : t.slice(0, TITLE_CHARS).replace(/\s+\S*$/, "") + "…";
}

function finish(conv: MockConversation, turn: AssistantTurn) {
  conv.messages.push(assistantMessage(turn));
  conv.updated_at = new Date().toISOString();
  save();
}

function startTurn(conv: MockConversation, text: string, signal?: AbortSignal | null): Response {
  const user = userMessage(text);
  conv.messages.push(user);
  if (conv.title === NEW_CHAT) conv.title = titleFrom(text);
  conv.updated_at = user.created_at;
  save();
  busy.add(conv.id);

  const rollback = () => {
    conv.messages = conv.messages.filter((m) => m.id !== user.id); // the title stays, like the backend
    save();
  };
  const q = text.toLowerCase().trim();
  const slow = /\bslow\b/.test(q);
  const words = q.split(/\s+/).filter(Boolean);

  return sse(
    async (emit) => {
      if (/\berror\b/.test(q)) {
        await runSteps(emit, plan("short"), slow);
        emit.step({ node: "retrieve", label: LABELS.retrieve, status: "running" });
        await emit.wait(1500);
        rollback();
        emit.error(ERROR_TEXT);
        return;
      }
      if (GREETING_RE.test(q) && words.length <= 6) {
        const steps = await runSteps(emit, plan("short"), slow);
        const turn: AssistantTurn = { kind: "greeting", message_id: id(), text: GREETING_TEXT, steps };
        finish(conv, turn);
        emit.final(turn);
        return;
      }
      if (REFUSAL_RE.test(q)) {
        const steps = await runSteps(emit, plan("short"), slow);
        const turn: AssistantTurn = { kind: "refusal", message_id: id(), text: REFUSAL_TEXT, steps };
        finish(conv, turn);
        emit.final(turn);
        return;
      }

      // Follow-up ("what about complications?") -> rewritten question about the last topic.
      // "More detail" button, or a typed follow-up: rewritten into a full question about the last topic.
      const moreDetail = isMoreDetailRequest(text);
      const topic = FOLLOW_UP_RE.test(q) || moreDetail ? lastTopic(conv) : null;
      const rewritten = topic ? (moreDetail ? `Explain ${topic} in more detail.` : rewriteFollowUp(text, topic)) : null;
      const script = findAnswer(rewritten ?? q);

      if (!script && words.length <= 2) {
        const questions: ClarifyQuestion[] = /discharge/.test(q) ? DISCHARGE_QUESTIONS : SUBJECT_QUESTIONS;
        const steps = await runSteps(emit, plan("clarify", [], questions.length), slow);
        const turn: AssistantTurn = { kind: "clarify", message_id: id(), questions, steps };
        finish(conv, turn);
        emit.final(turn);
        return;
      }
      if (script) {
        const steps = await runSteps(emit, plan("answer", script.citations), slow, script.text);
        const turn = answerTurn(script, steps, rewritten);
        finish(conv, turn);
        emit.final(turn);
        return;
      }
      const steps = await runSteps(emit, plan("idk"), slow);
      const turn: AssistantTurn = { kind: "idk", message_id: id(), text: IDK_TEXT, steps };
      finish(conv, turn);
      emit.final(turn);
    },
    signal,
    rollback,
    () => busy.delete(conv.id),
  );
}

/** Turns clarify picks into one question, e.g. "What are the causes and types of ear discharge?" */
function mergeQuestion(conv: MockConversation, card: Message, answers: ClarifyAnswer[]): string {
  const pick = (a: ClarifyAnswer) => a.selected.map((s) => (s === "Other" ? (a.other ?? "").trim() : s)).filter(Boolean);
  const turn = card.turn as Extract<AssistantTurn, { kind: "clarify" }>;
  if (turn.questions === DISCHARGE_QUESTIONS || turn.questions[0]?.question === DISCHARGE_QUESTIONS[0].question) {
    const where = pick(answers[0]).map((s) => s.toLowerCase());
    const what = pick(answers[1] ?? { question_id: 2, selected: ["Causes"] }).map((s) => s.toLowerCase());
    const join = (xs: string[]) => (xs.length > 1 ? `${xs.slice(0, -1).join(", ")} and ${xs.at(-1)}` : xs[0]);
    return `What are the ${join(what)} of ${join(where)} discharge?`;
  }
  const asked = conv.messages[conv.messages.indexOf(card) - 1]?.text ?? "";
  return `${asked} (${pick(answers[0]).join(", ")})`;
}

function startClarify(conv: MockConversation, card: Message, answers: ClarifyAnswer[], signal?: AbortSignal | null): Response {
  card.clarify_answers = answers;
  save();
  busy.add(conv.id);
  const rollback = () => {
    card.clarify_answers = null; // the card is answerable again
    save();
  };
  const merged = mergeQuestion(conv, card, answers);
  const script = findAnswer(merged);

  return sse(
    async (emit) => {
      if (script) {
        const steps = await runSteps(emit, plan("merge-answer", script.citations), false, script.text);
        const turn = answerTurn(script, steps, merged);
        finish(conv, turn);
        emit.final(turn);
      } else {
        const steps = await runSteps(emit, plan("merge-idk"));
        const turn: AssistantTurn = { kind: "idk", message_id: id(), text: IDK_TEXT, steps };
        finish(conv, turn);
        emit.final(turn);
      }
    },
    signal,
    rollback,
    () => busy.delete(conv.id),
  );
}

/** Same checks as the backend's check_picks. Returns an error Response, or the cleaned answers. */
function checkPicks(questions: ClarifyQuestion[], answers: ClarifyAnswer[]): Response | ClarifyAnswer[] {
  const byId = new Map(answers.map((a) => [a.question_id, a]));
  if (byId.size !== answers.length || byId.size !== questions.length || questions.some((q) => !byId.has(q.id))) {
    return fail(422, "Answer each question exactly once");
  }
  const out: ClarifyAnswer[] = [];
  for (const q of questions) {
    const a = byId.get(q.id)!;
    const other = (a.other ?? "").trim() || null;
    if (!a.selected?.length) return fail(422, `Pick at least one option for: ${q.question}`);
    if (a.selected.some((s) => !q.options.includes(s))) return fail(422, `Unknown option for: ${q.question}`);
    if (a.selected.includes("Other") && !other) return fail(422, `Type your answer for "Other": ${q.question}`);
    out.push({ question_id: q.id, selected: [...new Set(a.selected)], other: a.selected.includes("Other") ? other : null });
  }
  return out;
}

// ---------- routes ----------

function userFrom(init: RequestInit): string | null {
  const headers = (init.headers ?? {}) as Record<string, string>;
  const auth = headers.Authorization ?? headers.authorization ?? "";
  const token = auth.startsWith("Bearer ") ? auth.slice(7) : "";
  return db.tokens[token] ?? null;
}

function conversationOut(c: MockConversation) {
  return { id: c.id, title: c.title, updated_at: c.updated_at };
}

function findMessage(email: string, messageId: string) {
  for (const conv of db.conversations) {
    if (conv.owner !== email) continue;
    const i = conv.messages.findIndex((m) => m.id === messageId);
    if (i !== -1) return { conv, message: conv.messages[i], index: i };
  }
  return null;
}

const EMAIL_RE = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;

export async function mockFetch(path: string, init: RequestInit = {}): Promise<Response> {
  await sleep(latency(), init.signal);
  const method = (init.method ?? "GET").toUpperCase();
  const url = new URL(path, "http://mock.local");
  const p = url.pathname.replace(/\/+$/, "") || "/";
  const body = typeof init.body === "string" ? (JSON.parse(init.body) as Record<string, unknown>) : {};

  // --- no login needed ---
  if (method === "GET" && p === "/health") return json(200, { status: "ok" });

  if (method === "POST" && (p === "/auth/register" || p === "/auth/login")) {
    const email = String(body.email ?? "").trim().toLowerCase();
    const password = String(body.password ?? "");
    if (p === "/auth/register") {
      if (!EMAIL_RE.test(email)) return invalid("email", "value is not a valid email address: An email address must have an @-sign.");
      if (password.length < 8) return invalid("password", "String should have at least 8 characters");
      if (db.users[email]) return fail(409, "An account with this email already exists");
      db.users[email] = { password };
    } else if (db.users[email]?.password !== password) {
      return fail(401, "Wrong email or password");
    }
    const token = `mock.${id()}`;
    db.tokens[token] = email;
    save();
    return json(p === "/auth/register" ? 201 : 200, { token });
  }

  // --- login needed ---
  const email = userFrom(init);
  if (!email) return fail(401, "Not logged in");

  if (method === "GET" && p === "/auth/me") return json(200, { email });

  if (p === "/conversations") {
    if (method === "GET") {
      const mine = db.conversations.filter((c) => c.owner === email);
      mine.sort((a, b) => b.updated_at.localeCompare(a.updated_at));
      return json(200, mine.map(conversationOut));
    }
    if (method === "POST") {
      const conv: MockConversation = { id: id(), owner: email, title: NEW_CHAT, updated_at: new Date().toISOString(), messages: [] };
      db.conversations.push(conv);
      save();
      return json(201, conversationOut(conv));
    }
  }

  const convMatch = /^\/conversations\/([^/]+)(\/messages|\/clarify)?$/.exec(p);
  if (convMatch) {
    const conv = db.conversations.find((c) => c.id === convMatch[1] && c.owner === email);
    if (!conv) return fail(404, "Conversation not found");
    const sub = convMatch[2];

    if (!sub && method === "GET") {
      return json(200, {
        conversation: conversationOut(conv),
        messages: conv.messages,
        busy: busy.has(conv.id),
        awaiting_clarify: !!pendingCard(conv),
      });
    }
    if (!sub && method === "PATCH") {
      const title = String(body.title ?? "").split(/\s+/).filter(Boolean).join(" ");
      if (!title) return invalid("title", "Value error, title is empty");
      if (title.length > 200) return invalid("title", "String should have at most 200 characters");
      conv.title = title;
      save();
      return json(200, conversationOut(conv));
    }
    if (!sub && method === "DELETE") {
      if (busy.has(conv.id)) return fail(409, "The assistant is still answering in this conversation");
      db.conversations = db.conversations.filter((c) => c !== conv);
      save();
      return noContent();
    }
    if (sub === "/messages" && method === "POST") {
      const text = String(body.text ?? "").trim();
      if (!text) return invalid("text", "Value error, message is empty");
      if (text.length > 4000) return invalid("text", "String should have at most 4000 characters");
      if (busy.has(conv.id)) return fail(409, "The assistant is still answering in this conversation");
      if (pendingCard(conv)) return fail(409, CLARIFY_FIRST);
      return startTurn(conv, text, init.signal);
    }
    if (sub === "/clarify" && method === "POST") {
      if (busy.has(conv.id)) return fail(409, "The assistant is still answering in this conversation");
      const card = pendingCard(conv);
      if (!card) return fail(409, "There is no question waiting for your answer");
      const answers = (body.answers ?? []) as ClarifyAnswer[];
      if (!Array.isArray(answers) || answers.length < 1 || answers.length > 3) {
        return invalid("answers", "List should have at least 1 item after validation, not 0");
      }
      const checked = checkPicks((card.turn as Extract<AssistantTurn, { kind: "clarify" }>).questions, answers);
      if (checked instanceof Response) return checked;
      return startClarify(conv, card, checked, init.signal);
    }
  }

  const msgMatch = /^\/messages\/([^/]+)\/(feedback|web-search)$/.exec(p);
  if (msgMatch && method === "POST") {
    const found = findMessage(email, msgMatch[1]);
    if (!found) return fail(404, "Message not found");
    const { conv, message, index } = found;

    if (msgMatch[2] === "feedback") {
      if (body.rating !== "up" && body.rating !== "down") return invalid("rating", "Input should be 'up' or 'down'");
      message.feedback = body.rating;
      if (body.comment) db.feedbackComments[message.id] = String(body.comment);
      else delete db.feedbackComments[message.id];
      save();
      return noContent();
    }

    const kind = message.turn?.kind;
    if (kind !== "answer" && kind !== "idk") return fail(409, "Web search is offered only under answers");
    if (message.web_results) return json(200, message.web_results);
    const asked =
      (message.turn?.kind === "answer" && message.turn.rewritten_question) ||
      [...conv.messages.slice(0, index)].reverse().find((m) => m.role === "user")?.text ||
      "";
    await sleep(900, init.signal);
    if (/offline/i.test(asked)) return fail(503, WEB_UNAVAILABLE);
    message.web_results = mockWebSearch(asked);
    save();
    return json(200, message.web_results);
  }

  if (method === "GET" && p === "/books") return json(200, MOCK_BOOKS);

  if ((method === "POST" || method === "GET") && p === "/daily-quote") {
    const day = Math.floor(Date.now() / 86_400_000);
    return json(200, QUOTES[day % QUOTES.length]);
  }

  if (method === "POST" && p === "/warmup") {
    const status = db.warm ? "warm" : "warming";
    db.warm = true;
    save();
    return json(200, { status });
  }

  return fail(404, "Not Found");
}

// ---------- start ----------

db = load();
busy = new Set<string>();
startBusyDemo();
