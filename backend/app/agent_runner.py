"""Runs the Phase 13 LangGraph agent (agent/graph.py) for the API. Nothing here changes how the agent thinks.

One conversation = one LangGraph thread (thread_id = conversation id). Checkpoints live in Postgres
(PostgresSaver), so conversation memory and a paused clarify question survive a server restart.

One turn = one TurnJob:
    the route checks everything, claims the conversation (one turn at a time per conversation), saves the user
    message, then starts a TurnJob. Its worker thread runs graph.stream(stream_mode="tasks") and appends events to
    a list, then wakes the SSE response on the event loop (loop.call_soon_threadsafe). The response waits on an
    asyncio.Event, so a waiting stream holds NO thread: FastAPI's 40-thread pool stays free for other requests,
    and the number of live answers is limited by the GPU, not by threads. Events sent:
        event: step   {"node", "label", "status": "running"}               a node started
        event: step   {"node", "label", "status": "done", "detail", "ms"}  it finished
        event: reset  {}                     an answer attempt starts: clear any partial text shown so far
        event: delta  {"text"}               the next piece of the answer as gpt-oss writes it (2026-12-16)
        event: final  AssistantTurn                                         saved as an assistant message
        event: error  {"message"}
    plus ": ping" comments every 10 s while a node is busy (keeps proxies from closing the connection).

If the student closes the page / presses Stop (the browser aborts the request), the worker stops at the next node
boundary (the LLM call already running finishes) and the turn is rolled back: the user message is deleted (or the
clarify picks are cleared), so the database matches what the agent remembers and "Try again" can resend the text.
A run that fails is rolled back the same way. A new message on a conversation whose last run failed starts fresh
from START (LangGraph drops the pending step; checked on a toy graph). A conversation waiting on a clarify card
takes no new message at all (routes/conversations.py: answer the card first, or open a new chat).

Only plain labels go to the browser; the agent's full internal step log (prompts' outputs, chunk ids, tokens) is
saved in messages.agent_steps and in data/agent/traces/api.jsonl (qid = assistant message id).
"""

import asyncio
import json
import logging
import sys
import threading
import time
from collections import deque
from collections.abc import AsyncIterator

from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.types import Command
from openai import APIConnectionError, APITimeoutError
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from .config import REPO, settings
from .db import SessionLocal
from .models import Conversation, Message, now

sys.path.insert(0, str(REPO / "agent"))
import graph as G  # noqa: E402  (imports tools -> pilot, which reads the repo-root .env)
import prompts as PR  # noqa: E402
import tools as T  # noqa: E402
from tracelog import Trace  # noqa: E402

log = logging.getLogger("mbbs.agent")

TRACE_PATH = REPO / "data" / "agent" / "traces" / "api.jsonl"
PING_S = 10

BOOK_TITLES = {"park_psm": "Park's Preventive and Social Medicine", "khurana_ophthal": "Khurana Ophthalmology",
               "dhingra_ent": "Dhingra ENT", "bardale_fmt": "Bardale Forensic Medicine"}

# What the student sees for each node. Nodes not listed (greet, refuse, ask_user, remember) are instant or
# internal and are not shown.
LABELS = {"rewrite": "Reading your message",
          "router": "Understanding your question",
          "retrieve": "Searching the textbooks",
          "answer": "Writing the answer",
          "crag": "Not found yet, searching again more carefully",
          "peek": "Looking at related topics in the books",
          "clarify": "Preparing a few questions for you",
          "merge": "Putting your choices together"}

IDK_TEXT = "I don't know based on the four textbooks. I couldn't find this in Park's PSM, Khurana, Dhingra or Bardale."
ERROR_TEXT = "Something went wrong while answering. Please try again."
LLM_DOWN_TEXT = "The answer server did not respond. It may still be waking up; please try again in a minute."


class Cancelled(Exception):
    pass


_NOTHING = object()  # "no event waiting" (None is the end-of-stream marker)


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


def _books(chunks: list[dict] | None) -> str | None:
    if not chunks:
        return None
    seen = list(dict.fromkeys(BOOK_TITLES.get(c["book_id"], c["book_id"]) for c in chunks))
    return f"{len(chunks)} passages from " + (seen[0] if len(seen) == 1 else ", ".join(seen[:-1]) + " and " + seen[-1])


def step_detail(node: str, result: dict | None) -> str | None:
    """A short, safe line for the finished step (no book text, no internals)."""
    result = result or {}
    if node in ("retrieve", "crag"):
        return _books(result.get("chunks"))
    if node == "clarify":
        n = len((result.get("clarify") or {}).get("questions", []))
        return f"{n} question{'s' if n != 1 else ''}"
    return None


class AgentRunner:
    def __init__(self):
        self.pool: ConnectionPool | None = None
        self.saver: PostgresSaver | None = None
        self.graph = None
        self._busy: set[str] = set()
        self._lock = threading.Lock()
        self._chunk_meta: dict[str, tuple[str, str | None, list[int]]] = {}
        self.book_files: dict[str, str] = {}   # book id -> PDF file name in corpus/ (from the chunks)
        self._warm_at = 0.0
        self._warming = False

    # ---------- lifecycle ----------

    def start(self):
        self.pool = ConnectionPool(settings.pg_conninfo, min_size=1, max_size=10, open=True,
                                   kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row})
        self.saver = PostgresSaver(self.pool)
        self.saver.setup()                          # creates/upgrades LangGraph's checkpoint tables
        self.graph = G.build(checkpointer=self.saver)
        G.set_trace(Trace(TRACE_PATH, run_id="api"))
        # chapter + section for citations (the agent's citations carry only book, pages and chunk id)
        # chapter, section and PDF pages for citations (the agent's citations carry only book, pages, chunk id)
        for c in T.P.load_chunks():
            path = c.get("heading_path") or []
            self._chunk_meta[c["chunk_id"]] = (c.get("chapter") or "", path[-1] if path else None, c["pdf_pages"])
            self.book_files.setdefault(c["book_id"], c["pdf_file"])
        log.info("agent ready: %d chunks, checkpoints in Postgres", len(self._chunk_meta))

    def stop(self):
        if self.pool is not None:
            self.pool.close()

    # ---------- one turn at a time per conversation ----------

    def claim(self, conv_id: str) -> bool:
        with self._lock:
            if conv_id in self._busy:
                return False
            self._busy.add(conv_id)
            return True

    def release(self, conv_id: str):
        with self._lock:
            self._busy.discard(conv_id)

    def is_busy(self, conv_id: str) -> bool:
        with self._lock:
            return conv_id in self._busy

    # ---------- graph state ----------

    @staticmethod
    def cfg(conv_id: str) -> dict:
        return {"configurable": {"thread_id": conv_id}}

    def waiting_on_clarify(self, conv_id: str) -> bool:
        """True if the agent can take the student's picks: paused at the clarify interrupt, or a resumed run
        failed after it (then it continues from where it stopped)."""
        st = self.graph.get_state(self.cfg(conv_id))
        return bool(st.interrupts or st.next)

    def delete_thread(self, conv_id: str):
        self.saver.delete_thread(conv_id)

    # ---------- AssistantTurn from the final graph state ----------

    def build_turn(self, message_id: str, snapshot, steps: list[dict]) -> dict:
        v = snapshot.values
        base = {"message_id": message_id, "steps": steps}
        if snapshot.interrupts:
            qs = snapshot.interrupts[0].value["questions"]
            return {"kind": "clarify", **base,
                    "questions": [{"id": i, "question": q["question"], "options": q["options"]}
                                  for i, q in enumerate(qs, start=1)]}
        route = v.get("route") or []
        if "greet" in route:
            return {"kind": "greeting", **base, "text": v.get("reply") or PR.GREETING}
        if "refuse" in route:
            return {"kind": "refusal", **base, "text": v.get("reply") or PR.REFUSAL}
        text = (v.get("answer") or "").strip()
        if not text or T.is_idk(text):
            return {"kind": "idk", **base, "text": IDK_TEXT}
        turn = {"kind": "answer", **base, "text": text, "citations": [self._citation(c) for c in v.get("citations") or []]}
        q, msg = (v.get("question") or "").strip(), (v.get("message") or "").strip()
        if q and q != msg:  # rewritten from the conversation, or merged after a clarify card
            turn["rewritten_question"] = q
        return turn

    def _citation(self, c: dict) -> dict:
        chapter, section, pdf = self._chunk_meta.get(c["chunk_id"], ("", None, [1, 1]))
        return {"n": c["n"], "book": c["book_id"], "book_title": BOOK_TITLES.get(c["book_id"], c["book_id"]),
                "chapter": chapter, "section": section, "pages": c["pages"],
                "pdf_page": pdf[0], "pdf_page_end": pdf[1]}

    # ---------- warmup ----------

    def mark_warm(self):
        self._warm_at = time.monotonic()

    def warmup(self) -> str:
        """Wake the gpt-oss server on Modal in the background (a cold start boots a GPU: ~1-2 min, and costs).
        With ANSWER_PROVIDER=openai there is nothing to wake."""
        if T.P.answer_provider() == "openai":
            return "warm"
        with self._lock:
            if self._warming:
                return "warming"
            if time.monotonic() - self._warm_at < settings.warm_window_s:
                return "warm"
            self._warming = True

        def run():
            try:
                T.P.warm("gptoss")
                self.mark_warm()
            except Exception:
                log.exception("warmup failed")
            finally:
                with self._lock:
                    self._warming = False

        threading.Thread(target=run, name="warmup", daemon=True).start()
        return "warming"


runner = AgentRunner()


class TurnJob:
    """One agent run for one conversation. Started by the route (after claim()); always releases the claim."""

    def __init__(self, conv_id: str, graph_input, message_id: str, *, user_message_id: str | None = None,
                 clarify_message_id: str | None = None):
        self.conv_id, self.input, self.message_id = conv_id, graph_input, message_id
        self.user_message_id, self.clarify_message_id = user_message_id, clarify_message_id
        self.cancel = threading.Event()
        # worker -> SSE hand-off: the worker appends under the lock; the SSE side attaches its event loop and
        # an asyncio.Event when it starts reading (events that come earlier just wait in the list)
        self._items: deque = deque()
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._wake: asyncio.Event | None = None
        threading.Thread(target=self._work, name=f"turn-{conv_id[:8]}", daemon=True).start()

    def _put(self, item):
        """Called from the worker thread: store the event and wake the SSE reader on its event loop."""
        with self._lock:
            self._items.append(item)
            loop, wake = self._loop, self._wake
        if loop is not None:
            try:
                loop.call_soon_threadsafe(wake.set)
            except RuntimeError:  # the event loop has closed (server shutting down)
                pass

    # ---------- worker thread ----------

    def _work(self):
        cfg, steps, started = AgentRunner.cfg(self.conv_id), [], {}
        cfg["configurable"]["stream_answer"] = True  # answer text as it's written (graph._live_text)
        try:
            for mode, ev in runner.graph.stream(self.input, cfg, stream_mode=["tasks", "custom"]):
                if self.cancel.is_set():
                    raise Cancelled
                if mode == "custom":  # answer text: "reset" starts an attempt, "delta" is the next piece
                    if ev.get("type") == "delta" and ev.get("text"):
                        self._put(("delta", {"text": ev["text"]}))
                    elif ev.get("type") == "reset":
                        self._put(("reset", {}))
                    continue
                node, label = ev["name"], LABELS.get(ev["name"])
                if "triggers" in ev:  # a node started
                    started[ev["id"]] = time.perf_counter()
                    if label:
                        self._put(("step", {"node": node, "label": label, "status": "running"}))
                elif label and not ev.get("error") and not ev.get("interrupts"):  # a node finished
                    s = {"node": node, "label": label, "detail": step_detail(node, ev.get("result")),
                         "ms": round((time.perf_counter() - started.get(ev["id"], time.perf_counter())) * 1000)}
                    steps.append(s)
                    self._put(("step", {**s, "status": "done"}))
            # the run finished: from here on the turn is kept even if the browser has gone
            snapshot = runner.graph.get_state(cfg)
            turn = runner.build_turn(self.message_id, snapshot, steps)
            self._save(turn, snapshot.values.get("steps") or [], snapshot.values.get("question"))
            runner.mark_warm()
            self._put(("final", turn))
        except Cancelled:
            log.info("turn cancelled (client gone): conversation %s", self.conv_id)
            self._rollback()
        except Exception as e:
            log.exception("turn failed: conversation %s", self.conv_id)
            self._rollback()
            down = isinstance(e, (APIConnectionError, APITimeoutError))
            self._put(("error", {"message": LLM_DOWN_TEXT if down else ERROR_TEXT}))
        finally:
            runner.release(self.conv_id)
            self._put(None)

    def _save(self, turn: dict, agent_steps: list, question: str | None):
        with SessionLocal() as db:
            db.add(Message(id=self.message_id, conversation_id=self.conv_id, role="assistant", turn=turn,
                           agent_steps=agent_steps, question=question, created_at=now()))
            conv = db.get(Conversation, self.conv_id)
            if conv is not None:
                conv.updated_at = now()
            db.commit()

    def _rollback(self):
        try:
            with SessionLocal() as db:
                if self.user_message_id:
                    m = db.get(Message, self.user_message_id)
                    if m is not None:
                        db.delete(m)
                if self.clarify_message_id:
                    m = db.get(Message, self.clarify_message_id)
                    if m is not None:
                        m.clarify_answers = None  # the card is answerable again
                db.commit()
        except Exception:
            log.exception("rollback failed: conversation %s", self.conv_id)

    # ---------- SSE side (async, in the request) ----------

    def _pop(self):
        with self._lock:
            return self._items.popleft() if self._items else _NOTHING

    async def events(self) -> AsyncIterator[str]:
        wake = asyncio.Event()
        with self._lock:
            self._loop, self._wake = asyncio.get_running_loop(), wake
        try:
            while True:
                item = self._pop()
                if item is _NOTHING:
                    wake.clear()
                    item = self._pop()  # an event may have arrived between the first look and clear()
                if item is _NOTHING:
                    try:
                        await asyncio.wait_for(wake.wait(), PING_S)
                    except TimeoutError:
                        yield ": ping\n\n"
                    continue
                if item is None:
                    return
                yield sse(*item)
        finally:
            self.cancel.set()  # the browser left (or the run ended: then this does nothing)


def start_message_turn(conv_id: str, user_message_id: str, text: str, assistant_id: str) -> TurnJob:
    return TurnJob(conv_id, G.new_turn(assistant_id, text), assistant_id, user_message_id=user_message_id)


def start_clarify_turn(conv_id: str, clarify_message_id: str, answers: list[dict], assistant_id: str) -> TurnJob:
    """answers are in question order: [{"selected": [...], "other": str | None}] (what graph.merge reads)."""
    st = runner.graph.get_state(AgentRunner.cfg(conv_id))
    graph_input = Command(resume={"answers": answers}) if st.interrupts else None  # None = continue a failed run
    return TurnJob(conv_id, graph_input, assistant_id, clarify_message_id=clarify_message_id)
