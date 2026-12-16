// All data shapes the app uses. They mirror backend/app/schemas.py (OpenAPI at /docs is the contract).

export type Book = "park_psm" | "khurana_ophthal" | "dhingra_ent" | "bardale_fmt";

export interface Citation {
  n: number;
  book: Book;
  book_title: string;
  chapter: string;
  section?: string | null;
  /** Printed pages, already formatted: "p. 165" or "pp. 165-166". */
  pages: string;
  /** 1-based page in the PDF file: open the viewer here. */
  pdf_page: number;
  /** Same as pdf_page unless the passage runs onto the next page. */
  pdf_page_end: number;
}

export interface Step {
  node: string;
  label: string;
  detail?: string | null;
  ms?: number | null;
}

export interface ClarifyQuestion {
  id: number;
  question: string;
  /** 2-4 options; the last one is always "Other". */
  options: string[];
}

export interface AnswerTurn {
  kind: "answer";
  message_id: string;
  text: string;
  citations: Citation[];
  steps: Step[];
  rewritten_question?: string | null;
}
export interface IdkTurn {
  kind: "idk";
  message_id: string;
  text: string;
  steps: Step[];
}
export interface ClarifyTurn {
  kind: "clarify";
  message_id: string;
  questions: ClarifyQuestion[];
  steps: Step[];
}
export interface RefusalTurn {
  kind: "refusal";
  message_id: string;
  text: string;
  steps: Step[];
}
export interface GreetingTurn {
  kind: "greeting";
  message_id: string;
  text: string;
  steps: Step[];
}
export type AssistantTurn = AnswerTurn | IdkTurn | ClarifyTurn | RefusalTurn | GreetingTurn;

export interface ClarifyAnswer {
  question_id: number;
  selected: string[];
  other?: string | null;
}

export interface WebResult {
  title: string;
  url: string;
  /** e.g. "who.int" */
  site: string;
  snippet: string;
}
export interface WebSearch {
  query: string;
  results: WebResult[];
  searched_at: string;
}

export interface Message {
  id: string;
  role: "user" | "assistant";
  created_at: string;
  text?: string | null;
  turn?: AssistantTurn | null;
  feedback?: "up" | "down" | null;
  /** Clarify cards: null = waiting, [] = expired (rare), otherwise the student's picks. */
  clarify_answers?: ClarifyAnswer[] | null;
  web_results?: WebSearch | null;
}

export interface Conversation {
  id: string;
  title: string;
  updated_at: string;
}

export interface ConversationDetail {
  conversation: Conversation;
  messages: Message[];
  /** The agent is still working in this conversation. */
  busy: boolean;
  /** A clarify card is pending: lock the composer. */
  awaiting_clarify: boolean;
}

export interface BookInfo {
  book: Book;
  book_title: string;
  /** Pages in the PDF. */
  pages: number;
  pdf_url: string;
}

export interface Quote {
  quote: string;
  author: string;
}

export interface Me {
  email: string;
}

export type WarmupStatus = "warming" | "warm";

// ---------- live progress (SSE) ----------

/** A `step` event: "running" shows a spinner, "done" a check mark (with optional detail and ms). */
export interface StepEvent extends Step {
  status: "running" | "done";
}

/** One parsed event from the answer stream. `: ping` comments never reach the app. */
export type StreamEvent =
  | { type: "step"; step: StepEvent }
  /** The next piece of the answer text, as the model writes it. */
  | { type: "delta"; text: string }
  /** An answer attempt starts (e.g. the careful re-search): clear the partial text. */
  | { type: "reset" }
  | { type: "final"; turn: AssistantTurn }
  | { type: "error"; message: string };
