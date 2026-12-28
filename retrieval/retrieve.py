"""Phase 10: the pipeline's retrieval step (his choice, 2026-12-03): hybrid + graph walk on the notes collection,
fused with RRF, then the gpt-oss-20b LLM reranker -> top 5 chunks for the answer layer.

    question
      -> dense + BM25 + SPLADE on medical_mbbs_notes_v1 (top 50 each)      } fuse_rerank.lists_for
      -> graph walk over used facts in Neo4j (top 50 chunks)                }
      -> RRF(4 lists), top 20 + the graph's top 3 not already in it          fuse_rerank.rerank_pool
      -> gpt-oss-20b reads the question and the whole pool in one call,      fuse_rerank.rerank_call
         returns the 10 most useful passages, best first
      -> top 5 (with book, pages and stamp for citations)

TUNE results for exactly this setup: results/phase10_retrieval_tune.json["test_b_rerank"] on medical_mbbs_notes_v1
(recall@5 0.981, recall@20 0.991, MRR 0.868, cross-book both books in top 5 1.00).

Many questions are always sent together (retrieve_many, WORKERS at a time), never one after another.

    uv run retrieval/retrieve.py "What is the treatment of trachoma?"        # local check: top 5 ids + stamps
"""

import sys
import time
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "retrieval"))

import fuse_rerank as F  # noqa: E402

COLLECTION = "medical_mbbs_notes_v1"
TOP_K = 5
WORKERS = F.WORKERS
FIELDS = ["chunk_id", "book_id", "type", "stamp", "chapter", "heading_path", "pdf_pages", "printed_pages", "text"]


@cache
def _llm():
    import pilot as P
    return P.answer_llm()


def _pool(question: str) -> tuple[list[dict], list[str], float]:
    t = time.perf_counter()
    lists = F.lists_for(question, COLLECTION)
    return F.rerank_pool(lists), lists["seeds"], (time.perf_counter() - t) * 1000


def _finish(question: str, pool: list[dict], seeds: list[str], search_ms: float, top_k: int) -> dict:
    cl, model = _llm()
    r = F.rerank_call(cl, model, question, pool)
    by = F.chunks_by_id()
    top = [{f: by[h["chunk_id"]].get(f) for f in FIELDS} for h in r["ranked"][:top_k]]
    return {"question": question, "chunks": top, "pool_ids": [h["chunk_id"] for h in pool], "order": r["order"],
            "seeds": seeds, "rerank_json_ok": r["json_ok"], "search_ms": round(search_ms),
            "rerank_s": r["latency_s"], "tokens_in": r["tokens_in"], "tokens_out": r["tokens_out"]}


def retrieve(question: str, top_k: int = TOP_K) -> dict:
    pool, seeds, ms = _pool(question)
    return _finish(question, pool, seeds, ms, top_k)


def retrieve_many(questions: list[str], top_k: int = TOP_K, workers: int = WORKERS) -> list[dict]:
    """Local search for all questions first (fast, CPU), then every reranker call concurrently."""
    pools = [_pool(q) for q in questions]
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(lambda a: _finish(a[0], *a[1], top_k), zip(questions, pools)))


if __name__ == "__main__":
    import pilot as P
    if P.answer_provider() == "gptoss":
        P.warm("gptoss")
    out = retrieve(" ".join(sys.argv[1:]))
    print(f"seeds {out['seeds']}  search {out['search_ms']} ms  rerank {out['rerank_s']} s  json_ok {out['rerank_json_ok']}")
    for i, c in enumerate(out["chunks"], start=1):
        print(f"{i}. {c['chunk_id']}  {c['stamp']}  p.{c['printed_pages']}")
