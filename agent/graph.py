"""Phase 13: the LangGraph agent (his design, 2026-12-05). Fixed edges; the LLM only makes small strict-JSON choices.

    START -> rewrite -> router ─┬─ chat         -> greet   ──────────────────────────────┐
                                ├─ out_of_scope -> refuse  ──────────────────────────────┤
                                ├─ in_scope     -> retrieve (tool) -> answer ─┬─ answered ┤
                                │                                             └─ "I don't know" -> crag ┤
                                └─ vague        -> peek -> clarify -> ask_user (interrupt) -> merge -> router (once)
    after one clarification (asked_once): vague or out_of_scope again -> refuse
    every turn ends:  ... -> remember -> END

    rewrite   conversation memory (his OK, 2026-12-13). First message of a conversation: skipped (no LLM call).
              Later messages: gpt-oss reads the last 3 turns as real user/assistant turns, one JSON call
              {depends_on_history, question}: a follow-up becomes one standalone question naming the topic; a new
              topic is copied unchanged (code also keeps the raw message whenever depends_on_history is false).
              Everything after it (router, gate, clarify, search, answer, CRAG) works on that question; the answer
              model sees only the question + chunks, never the chat.
    remember  saves the turn {user message, question worked on, reply (cut to 600 chars)}; keeps the last 3.
              One conversation = one thread_id (the checkpointer keeps `history` between turns).

    router    gpt-oss-20b, one JSON call {intent, reason}; it judges INTENT only, never what the books cover
              (v3). Refuses (out_of_scope) only a message with nothing medical in it; every medical question goes
              to search, where "I don't know" (after CRAG) is the refusal; unsearchable -> vague (ask back). The agent asks back at most once: if the clarified question is still vague or out of
              scope, it is refused (his rule, 2026-12-05).
    retrieve  search_textbooks tool = retrieval/retrieve.py (hybrid + graph, RRF, gpt-oss reranker, top 5).
    answer    answer/answer.py answer_one (2-6 sentences, [n] citations, or the exact no-answer line).
    crag      one corrective round (Phase 12b), then answer again; the model may still say "I don't know".
    peek      hybrid top 15 chunks + their Phase 9 notes (no LLM, no rerank).
    clarify   gpt-oss, JSON: 1-3 questions, 2-4 options each; code checks the rules, makes every question
              multiselect and adds "Other" (free text) to each.
    ask_user  interrupt(): the graph pauses (InMemorySaver checkpoint) until the user's picks come back.
    merge     gpt-oss writes ONE clear question from the first message + the picks -> back to router.

Every node logs each action and decision twice: to the trace file (agent/tracelog.py; set with set_trace) and to the
state's `steps` list (returned to the caller: chat UI, eval, later the API).
Qwen3-32B is never used here (it is the fixed judge).
"""

import json
import re
import sys
import time
from pathlib import Path
from typing import Annotated, TypedDict

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "agent"))

import prompts as PR  # noqa: E402
import tools as T  # noqa: E402
from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402
from langchain_core.runnables import RunnableConfig  # noqa: E402
from langgraph.config import get_stream_writer  # noqa: E402
from langgraph.graph import END, START, StateGraph  # noqa: E402
from langgraph.types import interrupt  # noqa: E402

ROUTER_FEWSHOT = True   # set from the router A/B test (results/phase13_agent_tune.json["router_ab"])
_TRACE = None


def set_trace(trace):
    global _TRACE
    _TRACE = trace


def per_turn(old: list | None, new: list | None) -> list:
    """Reducer for route/steps: append within a turn; None (sent by new_turn) starts the next turn empty."""
    return [] if new is None else (old or []) + new


class AgentState(TypedDict, total=False):
    qid: str
    history: list[dict]        # earlier turns of this conversation (kept across turns): user, question, reply
    message: str               # what the user typed this turn
    standalone: str            # the message after the rewrite step (= message when it does not depend on history)
    depends: bool              # the rewrite step's decision
    question: str              # what the pipeline works on: standalone, or the merged question after clarifying
    asked_once: bool
    intent: str
    intent_reason: str
    peek: list[dict]
    clarify: dict              # {"questions": [{"question", "options", "multiselect"}]}
    user_reply: dict           # {"answers": [{"selected": [...], "other": str}]}
    chunks: list[dict]
    answer: str
    citations: list[dict]
    crag_fired: bool
    reply: str                 # what the user sees
    route: Annotated[list[str], per_turn]
    steps: Annotated[list[dict], per_turn]


def step(state: dict, node: str, action: str, **details) -> list[dict]:
    """Log one action/decision to the trace file and return it for the state's `steps`."""
    ev = {"node": node, "action": action, **details}
    if _TRACE is not None:
        _TRACE.log(state.get("qid", "-"), node, action, **details)
    return [ev]


def _json_call(messages: list[dict], name: str, schema: dict, max_tokens: int = 800) -> tuple[dict | None, dict]:
    cl, model = T.llm()
    t = time.perf_counter()
    r = cl.chat.completions.create(
        model=model, temperature=0, max_tokens=max_tokens, reasoning_effort="low", messages=messages,
        response_format={"type": "json_schema", "json_schema": {"name": name, "schema": schema}})
    meta = {"s": round(time.perf_counter() - t, 2), "tokens_in": r.usage.prompt_tokens,
            "tokens_out": r.usage.completion_tokens}
    try:
        return json.loads(r.choices[0].message.content or ""), meta
    except Exception:
        return None, meta


def route_message(message: str, fewshot: bool) -> tuple[str, str, bool, dict]:
    """The router's one LLM call (also used alone by the router test). -> (intent, reason, json_ok, meta)."""
    d, meta = _json_call(PR.router_messages(message, fewshot), "intent", PR.ROUTER_SCHEMA, max_tokens=400)
    if not d or d.get("intent") not in PR.INTENTS:
        return "in_scope", "router reply unreadable: default to search", False, meta  # unsure -> search
    return d["intent"], d.get("reason", ""), True, meta


# ---------- nodes ----------

def rewrite(state: AgentState) -> dict:
    msg, hist = state["message"], state.get("history") or []
    if not hist:
        s = step(state, "rewrite", "skip", depends=False, decision="first message: no history, no LLM call")
        return {"standalone": msg, "question": msg, "depends": False, "route": ["rewrite"], "steps": s}
    d, meta = _json_call(PR.rewrite_messages(hist, msg), "rewrite", PR.REWRITE_SCHEMA, max_tokens=400)
    depends = bool(d and d.get("depends_on_history"))
    q = (d or {}).get("question", "").strip() if depends else ""
    fallback = depends and not q
    if not q:  # new topic, unreadable reply, or empty rewrite: keep exactly what the user typed
        q, depends = msg, False
    decision = ("follow-up: rewritten with history" if depends else
                "unreadable or empty rewrite: raw message kept" if (d is None or fallback) else
                "does not depend on history: raw message kept")
    s = step(state, "rewrite", "standalone_question", message=msg, depends=depends, question=q,
             history_turns=len(hist), json_ok=d is not None, decision=decision, **meta)
    return {"standalone": q, "question": q, "depends": depends, "route": ["rewrite"], "steps": s}


QWORDS = {"what", "why", "how", "which", "when", "where", "who", "whom", "whose", "is", "are", "does", "do", "can",
          "should", "list", "name", "define", "describe", "explain", "enumerate", "classify", "compare", "differentiate",
          "mention", "give", "write", "discuss"}


def short_no_question(msg: str) -> bool:
    """The clarify gate (his request 2026-12-13; agent/clarify_gate_check.py: 0/81 real questions, 10/12 vague):
    4 words or fewer, no question word and no "?" = a topic alone, so it is asked back, whatever the router said."""
    words = re.findall(r"[A-Za-z0-9'-]+", msg.lower())
    return len(words) <= 4 and "?" not in msg and not (set(words) & QWORDS)


def router(state: AgentState) -> dict:
    q, asked = state["question"], bool(state.get("asked_once"))
    intent, reason, ok, meta = route_message(q, ROUTER_FEWSHOT)
    override = None
    if not asked and intent == "in_scope" and short_no_question(q):
        override = f"router said in_scope ({reason}); short with no question -> vague (code gate)"
        intent, reason = "vague", "short message with no question: ask back (code gate)"
    if asked and intent in ("vague", "out_of_scope"):
        decision = f"still {intent} after one clarification -> refuse"
    else:
        decision = {"chat": "greet", "out_of_scope": "refuse (not medical)",
                    "vague": "ask back", "in_scope": "search"}[intent]
    s = step(state, "router", "intent", question=q, intent=intent, reason=reason, decision=decision, override=override,
             json_ok=ok,
             fewshot=ROUTER_FEWSHOT, asked_once=asked, **meta)
    return {"intent": intent, "intent_reason": reason, "route": ["router"], "steps": s}


def greet(state: AgentState) -> dict:
    return {"reply": PR.GREETING, "route": ["greet"],
            "steps": step(state, "greet", "reply", reply="GREETING (fixed text)")}


def refuse(state: AgentState) -> dict:
    unclear = bool(state.get("asked_once")) and state.get("intent") == "vague"
    text, name = (PR.UNCLEAR, "UNCLEAR") if unclear else (PR.REFUSAL, "REFUSAL")
    return {"reply": text, "route": ["refuse"],
            "steps": step(state, "refuse", "reply", reply=f"{name} (fixed text)", reason=state.get("intent_reason"))}


def retrieve(state: AgentState) -> dict:
    r = T.search_textbooks.invoke({"question": state["question"]})
    s = step(state, "retrieve", "search_textbooks", question=state["question"], seeds=r["seeds"],
             pool=r["pool_ids"], rerank_order=r["order"], rerank_json_ok=r["rerank_json_ok"],
             top5=[{"chunk_id": c["chunk_id"], "book_id": c["book_id"], "stamp": c["stamp"]} for c in r["chunks"]],
             search_ms=r["search_ms"], rerank_s=r["rerank_s"], tokens_in=r["tokens_in"], tokens_out=r["tokens_out"])
    return {"chunks": r["chunks"], "route": ["retrieve"], "steps": s}


def _live_text(config: RunnableConfig | None):
    """The live app (backend runner) asks for the answer text as it's written: configurable stream_answer=True.
    Then each answer attempt starts with a "reset" and sends its text as "delta" events on the custom stream.
    Evaluations don't set it, so they make the plain, unchanged call."""
    if not ((config or {}).get("configurable") or {}).get("stream_answer"):
        return None
    write = get_stream_writer()
    write({"type": "reset"})
    return lambda piece: write({"type": "delta", "text": piece})


def answer(state: AgentState, config: RunnableConfig | None = None) -> dict:
    a = T.answer_from(state["question"], state["chunks"], _live_text(config))
    idk = T.is_idk(a["answer"])
    s = step(state, "answer", "answer", idk=idk, decision="'I don't know' -> CRAG round" if idk else "answered -> end",
             answer=a["answer"], citations=a["citations"], finish=a["finish"], s=a["answer_s"],
             tokens_in=a["tokens_in"], tokens_out=a["tokens_out"])
    return {"answer": a["answer"], "citations": a["citations"], "reply": a["answer"], "crag_fired": False,
            "route": ["answer"], "steps": s}


def crag(state: AgentState, config: RunnableConfig | None = None) -> dict:
    fx = T.corrective_round(state["question"], state["chunks"])
    s = step(state, "crag", "corrective_search", searches=fx["searches"], new_chunks=fx["new_chunks"],
             pool=fx["pool"], rerank_order=fx["order"], rerank_json_ok=fx["rerank_json_ok"],
             top5=[{"chunk_id": c["chunk_id"], "book_id": c["book_id"], "stamp": c["stamp"]} for c in fx["chunks"]],
             rewrite_s=fx["rewrite"]["s"], rerank_s=fx["rerank_s"], tokens_in=fx["tokens_in"],
             tokens_out=fx["tokens_out"])
    a = T.answer_from(state["question"], fx["chunks"], _live_text(config))
    idk = T.is_idk(a["answer"])
    s += step(state, "crag", "answer_again", idk=idk, decision="still 'I don't know' -> end" if idk else "answered",
              answer=a["answer"], citations=a["citations"], s=a["answer_s"], tokens_in=a["tokens_in"],
              tokens_out=a["tokens_out"])
    return {"chunks": fx["chunks"], "answer": a["answer"], "citations": a["citations"], "reply": a["answer"],
            "crag_fired": True, "route": ["crag"], "steps": s}


def peek(state: AgentState) -> dict:
    t = time.perf_counter()
    pk = T.peek(state["question"])
    s = step(state, "peek", "hybrid_top15", question=state["question"],
             hits=[{"chunk_id": p["chunk_id"], "book_id": p["book_id"], "has_note": p["note"] is not None}
                   for p in pk], ms=round((time.perf_counter() - t) * 1000))
    return {"peek": pk, "route": ["peek"], "steps": s}


def _clean_clarify(d: dict | None) -> tuple[list[dict], list[str]]:
    """Enforce the rules in code: 1-3 questions, 2-4 distinct options, no model-made 'Other', + our 'Other'."""
    fixes, out = [], []
    for q in (d or {}).get("questions", [])[:3]:
        opts, seen = [], set()
        for o in q.get("options", []):
            o = " ".join(str(o).split())
            if not o or o.lower() in seen or o.lower().startswith("other"):
                fixes.append(f"dropped option {o!r}")
                continue
            seen.add(o.lower())
            opts.append(o)
        if len(opts) > 4:
            fixes.append(f"cut {len(opts) - 4} options")
            opts = opts[:4]
        if len(opts) < 2 or not q.get("question", "").strip():
            fixes.append(f"dropped question {q.get('question')!r} (fewer than 2 options)")
            continue
        out.append({"question": q["question"].strip(), "options": opts + [PR.OTHER], "multiselect": True})
    if not out:
        fixes.append("no valid question: fallback to the four subjects")
        out = [{"question": "Which subject is your question about?",
                "options": ["Public health (Park's PSM)", "Eye (Khurana)", "Ear, nose, throat (Dhingra)",
                            "Forensic medicine (Bardale)", PR.OTHER], "multiselect": True}]
    return out, fixes


def clarify(state: AgentState) -> dict:
    notes = [f"[{p['stamp']}] {p['note'] or ''}".strip() for p in state["peek"]]
    d, meta = _json_call(PR.clarify_messages(state["question"], notes), "clarify", PR.CLARIFY_SCHEMA, max_tokens=1000)
    qs, fixes = _clean_clarify(d)
    s = step(state, "clarify", "ask_back", questions=qs, json_ok=d is not None, rule_fixes=fixes,
             decision=f"{len(qs)} clarifying question(s); waiting for the user", **meta)
    return {"clarify": {"questions": qs}, "route": ["clarify"], "steps": s}


def ask_user(state: AgentState) -> dict:
    # interrupt() pauses here; on resume LangGraph re-runs this node from the top and interrupt() returns the reply.
    # Nothing before interrupt() may have side effects (the clarify node already logged the questions).
    reply = interrupt({"type": "clarify", "message": state.get("standalone") or state["message"], **state["clarify"]})
    s = step(state, "ask_user", "user_reply", answers=reply.get("answers", []))
    return {"user_reply": reply, "route": ["ask_user"], "steps": s}


def merge(state: AgentState) -> dict:
    qs, ans = state["clarify"]["questions"], state["user_reply"].get("answers", [])
    first = state.get("standalone") or state["message"]
    d, meta = _json_call(PR.merge_messages(first, qs, ans), "merged", PR.MERGE_SCHEMA, max_tokens=500)
    merged = (d or {}).get("question", "").strip()
    if not merged:  # unreadable reply: plain join, still searchable
        picks = [o for a in ans for o in a.get("selected", []) if o != PR.OTHER] + [a["other"] for a in ans if a.get("other")]
        merged = f"{first} ({', '.join(picks)})"
    s = step(state, "merge", "merged_question", question=merged, json_ok=d is not None,
             decision="back to router once (asked_once = True)", **meta)
    return {"question": merged, "asked_once": True, "route": ["merge"], "steps": s}


def remember(state: AgentState) -> dict:
    turn = {"user": state["message"], "question": state.get("question") or state["message"],
            "reply": (state.get("reply") or "")[:PR.REPLY_CHARS]}
    hist = ((state.get("history") or []) + [turn])[-PR.HISTORY_TURNS:]
    s = step(state, "remember", "save_turn", history_turns=len(hist), decision="turn saved -> end")
    return {"history": hist, "steps": s}


# ---------- edges ----------

def after_router(state: AgentState) -> str:
    if state.get("asked_once") and state["intent"] in ("vague", "out_of_scope"):
        return "refuse"  # asked back once already and still unclear: reject
    return {"chat": "greet", "out_of_scope": "refuse", "vague": "peek"}.get(state["intent"], "retrieve")


def after_answer(state: AgentState) -> str:
    return "crag" if T.is_idk(state["answer"]) else "remember"


def build(checkpointer=None):
    g = StateGraph(AgentState)
    for name, fn in [("rewrite", rewrite), ("router", router), ("greet", greet), ("refuse", refuse),
                     ("retrieve", retrieve), ("answer", answer), ("crag", crag), ("peek", peek),
                     ("clarify", clarify), ("ask_user", ask_user), ("merge", merge), ("remember", remember)]:
        g.add_node(name, fn)
    g.add_edge(START, "rewrite")
    g.add_edge("rewrite", "router")
    g.add_conditional_edges("router", after_router, ["greet", "refuse", "peek", "retrieve"])
    g.add_edge("greet", "remember")
    g.add_edge("refuse", "remember")
    g.add_edge("retrieve", "answer")
    g.add_conditional_edges("answer", after_answer, ["crag", "remember"])
    g.add_edge("crag", "remember")
    g.add_edge("remember", END)
    g.add_edge("peek", "clarify")
    g.add_edge("clarify", "ask_user")
    g.add_edge("ask_user", "merge")
    g.add_edge("merge", "router")
    return g.compile(checkpointer=checkpointer or InMemorySaver())


def new_turn(qid: str, message: str) -> dict:
    """Input for one user message. Same thread_id = same conversation: `history` is not sent, so the checkpointer
    keeps it; every per-turn field is reset, and route/steps start empty (None -> per_turn reducer)."""
    return {"qid": qid, "message": message, "standalone": message, "depends": False, "question": message,
            "asked_once": False, "intent": None, "intent_reason": None, "peek": None, "clarify": None,
            "user_reply": None, "chunks": None, "answer": None, "citations": None, "crag_fired": False,
            "reply": None, "route": None, "steps": None}


start_state = new_turn  # one-message runs (eval tune/smoke) use a fresh thread each


if __name__ == "__main__":  # write + print the graph as Mermaid (no LLM, no GPU)
    m = build().get_graph().draw_mermaid()
    (ROOT / "agent" / "graph.mmd").write_text(m)
    print(m)
