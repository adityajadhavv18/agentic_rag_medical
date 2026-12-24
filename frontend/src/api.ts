/**
 * Every call to the backend lives here.
 *
 * Mock mode (VITE_MOCK=1, `npm run dev:mock`): the same functions run, but `fetch` is swapped for a fake
 * server in src/mock/ that answers in the browser (including the SSE stream), so the real parsing,
 * error and abort code is exercised. PDFs in mock mode come from the Vite dev server (real books in ../corpus).
 */
import type {
  AssistantTurn,
  BookInfo,
  ClarifyAnswer,
  Conversation,
  ConversationDetail,
  Me,
  Quote,
  StepEvent,
  StreamEvent,
  WarmupStatus,
  WebSearch,
} from "./types";

export const MOCK = import.meta.env.VITE_MOCK === "1";

/** Backend base URL. Empty in mock mode (same origin as the dev server, which serves the PDFs). */
export const API_URL = MOCK ? "" : (import.meta.env.VITE_API_URL || "http://127.0.0.1:8000").replace(/\/+$/, "");

// ---------- login token ----------

const TOKEN_KEY = "mbbs.token";

export function getToken(): string | null {
  return localStorage.getItem(TOKEN_KEY);
}
export function setToken(token: string) {
  localStorage.setItem(TOKEN_KEY, token);
}
export function clearToken() {
  localStorage.removeItem(TOKEN_KEY);
}

/** Called after any 401 on a logged-in request (the token is already cleared). The app sends the user to /login. */
let onUnauthorized: () => void = () => {};
export function setUnauthorizedHandler(fn: () => void) {
  onUnauthorized = fn;
}

// ---------- errors ----------

/** Any failed call. `status` 0 = network failure (no reply). `detail` is always a readable sentence. */
export class ApiError extends Error {
  readonly status: number;
  readonly detail: string;
  constructor(status: number, detail: string) {
    super(detail);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

const NETWORK_ERROR = "Can't reach the server. Check your connection and try again.";
const STREAM_CUT = "The connection was lost before the answer finished. Please try again.";

export function isAbort(err: unknown): boolean {
  return err instanceof DOMException && err.name === "AbortError";
}

/** Backend errors are {"detail": "..."}; FastAPI validation (422) errors have an array of {msg} instead. */
function readDetail(status: number, body: unknown): string {
  const detail = (body as { detail?: unknown } | null)?.detail;
  if (typeof detail === "string" && detail) return detail;
  if (Array.isArray(detail) && detail.length) {
    return detail
      .map((d) => String((d as { msg?: string }).msg ?? "").replace(/^Value error, /, ""))
      .filter(Boolean)
      .join(" · ");
  }
  if (status === 401) return "Please log in again.";
  if (status === 404) return "Not found.";
  if (status >= 500) return "The server had a problem. Please try again.";
  return `Request failed (${status}).`;
}

// ---------- low-level fetch ----------

async function doFetch(path: string, init: RequestInit): Promise<Response> {
  try {
    if (MOCK) {
      const { mockFetch } = await import("./mock/server"); // separate chunk, never loaded outside mock mode
      return await mockFetch(path, init);
    }
    return await fetch(API_URL + path, init);
  } catch (err) {
    if (isAbort(err)) throw err;
    if (MOCK) console.error("Mock server crashed:", err); // a mock bug, not a network problem
    throw new ApiError(0, NETWORK_ERROR);
  }
}

interface RequestOptions {
  method?: "GET" | "POST" | "PATCH" | "DELETE";
  body?: unknown;
  /** Send the login token (everything except register/login). */
  auth?: boolean;
  signal?: AbortSignal;
  accept?: string;
}

function buildInit({ method = "GET", body, auth = true, signal, accept = "application/json" }: RequestOptions): RequestInit {
  const headers: Record<string, string> = { Accept: accept };
  if (body !== undefined) headers["Content-Type"] = "application/json";
  const token = getToken();
  if (auth && token) headers.Authorization = `Bearer ${token}`;
  return { method, headers, body: body === undefined ? undefined : JSON.stringify(body), signal };
}

/** Throws ApiError for any non-2xx reply (and handles 401 = logged out). */
async function check(res: Response, auth: boolean): Promise<Response> {
  if (res.ok) return res;
  let body: unknown = null;
  try {
    body = await res.json();
  } catch {
    // no JSON body
  }
  if (res.status === 401 && auth) {
    clearToken();
    onUnauthorized();
  }
  throw new ApiError(res.status, readDetail(res.status, body));
}

async function request<T>(path: string, opts: RequestOptions = {}): Promise<T> {
  const auth = opts.auth ?? true;
  const res = await check(await doFetch(path, buildInit(opts)), auth);
  if (res.status === 204) return undefined as T;
  return (await res.json()) as T;
}

// ---------- SSE (answer streams) ----------

/**
 * Reads `event:` / `data:` blocks separated by blank lines. Comment lines (": ping", sent every 10 s)
 * are dropped here, so they never reach the app and never reset its "waking up" timer.
 */
class SseParser {
  private buffer = "";

  push(chunk: string): { event: string; data: string }[] {
    this.buffer += chunk.replace(/\r\n?/g, "\n");
    const out: { event: string; data: string }[] = [];
    let cut: number;
    while ((cut = this.buffer.indexOf("\n\n")) !== -1) {
      const block = this.buffer.slice(0, cut);
      this.buffer = this.buffer.slice(cut + 2);
      let event = "message";
      const data: string[] = [];
      for (const line of block.split("\n")) {
        if (!line || line.startsWith(":")) continue; // comment (ping) or empty
        const colon = line.indexOf(":");
        const field = colon === -1 ? line : line.slice(0, colon);
        let value = colon === -1 ? "" : line.slice(colon + 1);
        if (value.startsWith(" ")) value = value.slice(1);
        if (field === "event") event = value;
        else if (field === "data") data.push(value);
      }
      if (data.length) out.push({ event, data: data.join("\n") });
    }
    return out;
  }
}

function toStreamEvent(event: string, data: string): StreamEvent | null {
  let json: unknown;
  try {
    json = JSON.parse(data);
  } catch {
    return null;
  }
  if (event === "step") return { type: "step", step: json as StepEvent };
  if (event === "delta") {
    const text = (json as { text?: unknown }).text;
    return typeof text === "string" && text ? { type: "delta", text } : null;
  }
  if (event === "reset") return { type: "reset" };
  if (event === "final") return { type: "final", turn: json as AssistantTurn };
  if (event === "error") {
    const message = (json as { message?: string }).message || "Something went wrong while answering. Please try again.";
    return { type: "error", message };
  }
  return null;
}

export interface StreamOptions {
  /** Called for every step / final / error event, in order. */
  onEvent: (event: StreamEvent) => void;
  /** Abort = the Stop button. The backend then rolls back the user message (or the clarify picks). */
  signal?: AbortSignal;
}

/**
 * POSTs and reads the SSE reply. Resolves after `final` or `error` (both are delivered via onEvent).
 * Throws ApiError for HTTP errors before the stream starts (409 busy / clarify pending, 422, ...),
 * ApiError(0) if the connection drops mid-stream, and an AbortError if `signal` aborts.
 */
async function stream(path: string, body: unknown, { onEvent, signal }: StreamOptions): Promise<void> {
  const res = await check(
    await doFetch(path, buildInit({ method: "POST", body, signal, accept: "text/event-stream" })),
    true,
  );
  if (!res.body) throw new ApiError(0, STREAM_CUT);

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  const parser = new SseParser();
  try {
    for (;;) {
      let chunk: ReadableStreamReadResult<Uint8Array>;
      try {
        chunk = await reader.read();
      } catch (err) {
        if (isAbort(err) || signal?.aborted) throw new DOMException("Stopped", "AbortError");
        throw new ApiError(0, STREAM_CUT);
      }
      if (chunk.done) break;
      for (const raw of parser.push(decoder.decode(chunk.value, { stream: true }))) {
        const ev = toStreamEvent(raw.event, raw.data);
        if (!ev) continue;
        onEvent(ev);
        if (ev.type === "final" || ev.type === "error") return; // these two end the stream
      }
    }
  } finally {
    reader.cancel().catch(() => {});
  }
  throw new ApiError(0, STREAM_CUT); // ended without final/error
}

// ---------- auth ----------

export async function register(email: string, password: string): Promise<void> {
  const { token } = await request<{ token: string }>("/auth/register", {
    method: "POST",
    body: { email, password },
    auth: false,
  });
  setToken(token);
}

export async function login(email: string, password: string): Promise<void> {
  const { token } = await request<{ token: string }>("/auth/login", {
    method: "POST",
    body: { email, password },
    auth: false,
  });
  setToken(token);
}

export function logout() {
  clearToken();
}

export const getMe = () => request<Me>("/auth/me");

// ---------- conversations ----------

/** Newest first. */
export const listConversations = () => request<Conversation[]>("/conversations");

/** Title starts as "New chat"; the server sets it from the first message. */
export const createConversation = () => request<Conversation>("/conversations", { method: "POST" });

export const getConversation = (id: string) => request<ConversationDetail>(`/conversations/${id}`);

export const renameConversation = (id: string, title: string) =>
  request<Conversation>(`/conversations/${id}`, { method: "PATCH", body: { title } });

/** 409 if the agent is busy in this conversation. */
export const deleteConversation = (id: string) => request<void>(`/conversations/${id}`, { method: "DELETE" });

/** Ask a question (1-4000 chars). 409 if busy or a clarify card is pending. */
export const sendMessage = (conversationId: string, text: string, opts: StreamOptions) =>
  stream(`/conversations/${conversationId}/messages`, { text }, opts);

/** Answer the pending clarify card. 409 if none is pending, 422 for bad picks. */
export const answerClarify = (conversationId: string, answers: ClarifyAnswer[], opts: StreamOptions) =>
  stream(`/conversations/${conversationId}/clarify`, { answers }, opts);

// ---------- messages ----------

/** Sending again replaces the earlier rating. */
export const sendFeedback = (messageId: string, rating: "up" | "down", comment?: string | null) =>
  request<void>(`/messages/${messageId}/feedback`, {
    method: "POST",
    body: { rating, comment: comment?.trim() || null },
  });

/** Top 5 links from trusted medical sites. 409 if not an answer/idk; 503 if unavailable (detail says so). */
export const webSearch = (messageId: string) =>
  request<WebSearch>(`/messages/${messageId}/web-search`, { method: "POST" });

// ---------- books and PDFs ----------

export const listBooks = () => request<BookInfo[]>("/books");

/**
 * What react-pdf's <Document file={file} options={options}> needs to open a whole textbook by Range
 * requests: pdf.js fetches only the bytes of the pages being viewed (never the whole 29-291 MB file).
 */
export function pdfSource(pdfUrl: string) {
  const token = getToken();
  return {
    file: { url: API_URL + pdfUrl },
    options: {
      httpHeaders: token ? { Authorization: `Bearer ${token}` } : {},
      disableAutoFetch: true,
      disableStream: true,
    },
  };
}

// ---------- app start ----------

/** Thought of the day: a Quote to show, or null (204) when there's nothing to show. */
export async function getDailyQuote(): Promise<Quote | null> {
  return (await request<Quote | undefined>("/daily-quote", { method: "POST" })) ?? null;
}

/** Today's quote without using up the 12-hour turn: for the 💡 button of a browser with no saved quote. */
export async function getTodaysQuote(): Promise<Quote | null> {
  return (await request<Quote | undefined>("/daily-quote")) ?? null;
}

/** Starts the GPU booting in the background (first answer of a session can take ~2.5 min). */
export const warmup = () => request<{ status: WarmupStatus }>("/warmup", { method: "POST" });

export const health = () => request<{ status: string }>("/health", { auth: false });
