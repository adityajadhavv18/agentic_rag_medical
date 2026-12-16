"""Phase 13: the existing pipeline wrapped for the agent. Nothing here re-implements retrieval, answering or CRAG.

    search_textbooks   (a LangChain tool)  retrieval/retrieve.py: hybrid + graph -> RRF pool -> gpt-oss reranker -> top 5
    answer_from        answer/answer.py answer_one: gpt-oss answers with [n] citations, or the exact no-answer line
    corrective_round   answer/crag_idk.py corrective: rewrite -> book-filtered searches -> kept top 5 + new -> rerank
    peek               a fast hybrid search (no rerank, no LLM): top 15 chunks with their Phase 9 notes, for the clarifier

Local search (Qdrant + fastembed + Neo4j) runs under one lock: it takes ~64 ms, and the embedders are not shared
across threads. LLM calls are outside the lock, so many questions still run concurrently.
"""

import json
import sys
import threading
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for p in ("answer", "llm", "retrieval", "ingest", "kg", "agent"):
    sys.path.insert(0, str(ROOT / p))

import answer as A  # noqa: E402  (imports pilot first)
import crag as C  # noqa: E402
import pilot as P  # noqa: E402
import fuse_rerank as F  # noqa: E402
import baseline_retrieval as B  # noqa: E402
import retrieve as R  # noqa: E402
from eval_harness.metrics import is_refusal  # noqa: E402
from langchain_core.tools import tool  # noqa: E402

COLLECTION = R.COLLECTION
PEEK_K = 15
NOTES = ROOT / "data" / "notes" / "notes_v1.jsonl"
SEARCH_LOCK = threading.Lock()
B.COLLECTION = C.COLLECTION = COLLECTION


@cache
def llm():
    return P.client("gptoss"), P.E["GPTOSS_MODEL"]


@cache
def notes() -> dict:
    out = {}
    for line in NOTES.open():
        r = json.loads(line)
        if r.get("note"):
            out[r["chunk_id"]] = " ".join(r["note"].split())
    return out


@tool
def search_textbooks(question: str) -> dict:
    """Search the four MBBS textbooks for a question; returns the 5 most useful passages (book, pages, text)."""
    with SEARCH_LOCK:
        pool, seeds, ms = R._pool(question)
    return R._finish(question, pool, seeds, ms, R.TOP_K)


def answer_from(question: str, chunks: list[dict], on_text=None) -> dict:
    """on_text given (live app): stream the answer text to it as it's written; otherwise the plain call
    (evaluations)."""
    cl, model = llm()
    if on_text is None:
        return A.answer_one(cl, model, question, chunks)
    return A.answer_one_stream(cl, model, question, chunks, IdkGuard(on_text))


_IDK_STARTS = ("i don't know", "i do not know")


class IdkGuard:
    """Streams answer text on, except an "I don't know" answer (the CRAG trigger, is_idk): its opening words are
    held back until they can no longer turn into "I don't know", so a not-found reply never flashes on screen
    before the careful re-search replaces it."""

    def __init__(self, on_text):
        self.on_text, self.held, self.state = on_text, "", "hold"  # hold -> pass | drop

    def __call__(self, piece: str):
        if self.state == "pass":
            self.on_text(piece)
            return
        if self.state == "drop":
            return
        self.held += piece
        norm = " ".join(self.held.split()).lower().replace("’", "'")
        if any(norm.startswith(s) for s in _IDK_STARTS):
            self.state = "drop"  # it IS "I don't know": show nothing; the step timeline carries on
        elif not any(s.startswith(norm) for s in _IDK_STARTS):
            self.state = "pass"  # can no longer become "I don't know": release what was held
            self.on_text(self.held)


def corrective_round(question: str, top5: list[dict]) -> dict:
    """One CRAG round: exactly the steps of crag_idk.corrective (Phase 12b), for one question, built from the same
    Phase 12 functions so that only the local searches hold the lock:
    rewrite (LLM) -> book-filtered searches (local) -> kept top 5 + new chunks (max 23) -> graded rerank (LLM)."""
    cl, model = llm()
    rw = C.rewrite(cl, model, question, top5)
    have, new, per = {h["chunk_id"] for h in top5}, [], []
    with SEARCH_LOCK:
        for s in rw["searches"]:
            hits = C.search_filtered(s["query"], s["book"])
            per.append({**s, "top10": [h["chunk_id"] for h in hits]})
            for h in hits:
                if h["chunk_id"] not in have:
                    new.append(h)
                    have.add(h["chunk_id"])
    pool = list(top5) + new[:C.MAX_POOL - len(top5)]
    rr = C.graded_rerank(cl, model, question, pool)
    return {"rewrite": rw, "searches": per, "pool": [h["chunk_id"] for h in pool], "new_chunks": len(new),
            "order": rr["order"], "rerank_json_ok": rr["json_ok"], "rerank_s": rr["s"],
            "tokens_in": rw["tokens_in"] + rr["tokens_in"], "tokens_out": rw["tokens_out"] + rr["tokens_out"],
            "chunks": C.to_chunks(rr["ranked"])}


def peek(question: str, k: int = PEEK_K) -> list[dict]:
    with SEARCH_LOCK:
        ranked, _ = B.search_all(question)
    by, nt = F.chunks_by_id(), notes()
    out = []
    for h in ranked["hybrid"][:k]:
        c = by[h["chunk_id"]]
        out.append({"chunk_id": c["chunk_id"], "book_id": c["book_id"], "stamp": c["stamp"],
                    "note": nt.get(c["chunk_id"])})
    return out


def is_idk(answer: str) -> bool:
    """The Phase 12b trigger: the harness refusal rule (answer starts with "I don't know")."""
    return is_refusal(answer)
