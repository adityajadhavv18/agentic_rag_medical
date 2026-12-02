"""Phase 6: sanity questions and the retrieval-only baseline on `medical_mbbs_v1` (no LLM, $0).

Four retrievers, each searching the same collection:
  dense    bge-small query vector   -> top 50 by cosine
  bm25     BM25 query (Qdrant adds IDF) -> top 50
  splade   SPLADE query             -> top 50
  hybrid   RRF of the three lists (k=60; ranks only, never raw scores), as in cricket

Scoring uses the eval harness's own retrieval_scores (string match on chunk `text`, never `embed_text`):
  recall@5, recall@20   evidence parts found in the top 5 / 20 (all " ... " parts must be found)
  mrr                   1 / rank of the first chunk holding any evidence, within the top 20
  doc_hit@5             the item's source book appears in the top 5
  xb_both_books@20      cross-book items only: both evidence books appear in the top 20 (books from golden_map.json)
No-answer items have no evidence and are skipped, as in the harness.

    uv run ingest/baseline_retrieval.py sanity     # 10 hand-written questions: right book + chapter in the top 5?
    uv run ingest/baseline_retrieval.py tune       # TUNE split only. The test split is never run here.
    uv run ingest/baseline_retrieval.py tune --collection medical_mbbs_notes_v1   # Phase 9: same, on the notes
                                                   # collection -> results/phase9_notes_tune.json

Outputs: data/qdrant/{sanity,baseline_tune}_detail.json (questions, top-20 chunk ids and books; git-ignored),
results/phase6_baseline_tune.json (aggregate metrics only, no book text; committable).
"""

import json
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from functools import cache
from pathlib import Path

from eval_harness import load_golden
from eval_harness.metrics import retrieval_scores
from eval_harness.schema import PipelineOutput, QuestionResult
from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import QdrantClient, models

from qdrant_ingest import (BM25, BM25_MODEL, COLLECTION, DENSE, DENSE_MODEL, QDRANT_URL, SPLADE, SPLADE_MODEL)

if "--collection" in sys.argv:  # Phase 9: score another collection with the identical code
    COLLECTION = sys.argv[sys.argv.index("--collection") + 1]
TAG = "baseline" if COLLECTION == "medical_mbbs_v1" else "notes"

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = ROOT / "data" / "golden"
OUT = ROOT / "data" / "qdrant"
RESULTS = ROOT / "results"
DEPTH = 50  # each list's depth before fusion
RRF_K = 60
RETRIEVERS = [DENSE, BM25, SPLADE, "hybrid"]
FIELDS = ["chunk_id", "book_id", "chapter_n", "chapter", "type", "text"]
CATEGORIES = {"sim": "simple", "ex": "exact term", "tab": "table", "fig": "figure", "mp": "multi-part",
              "xb": "cross-book", "na": "no-answer"}
BOOKS = ["park_psm", "khurana_ophthal", "dhingra_ent", "bardale_fmt"]


@cache
def _client() -> QdrantClient:
    return QdrantClient(url=QDRANT_URL, timeout=60)


@cache
def _dense() -> TextEmbedding:
    return TextEmbedding(DENSE_MODEL)


@cache
def _sparse(model: str) -> SparseTextEmbedding:
    return SparseTextEmbedding(model)  # query side: no avg_len, length correction is document-only


def _search(query, using: str, k: int) -> list[dict]:
    pts = _client().query_points(COLLECTION, query=query, using=using, limit=k, with_payload=FIELDS).points
    return [p.payload for p in pts]


def search_all(question: str, k: int = DEPTH) -> tuple[dict[str, list[dict]], dict[str, float]]:
    """Return {retriever: ranked payloads} and {retriever: ms}. Hybrid time = the three searches + fusion."""
    ranked, ms = {}, {}
    t = time.perf_counter()
    ranked[DENSE] = _search(next(_dense().query_embed(question)).tolist(), DENSE, k)
    ms[DENSE] = (time.perf_counter() - t) * 1000
    for name, model in [(BM25, BM25_MODEL), (SPLADE, SPLADE_MODEL)]:
        t = time.perf_counter()
        sp = next(_sparse(model).query_embed(question))
        ranked[name] = _search(models.SparseVector(indices=sp.indices.tolist(), values=sp.values.tolist()), name, k)
        ms[name] = (time.perf_counter() - t) * 1000
    t = time.perf_counter()
    ranked["hybrid"] = rrf({n: ranked[n] for n in (DENSE, BM25, SPLADE)})
    ms["hybrid"] = ms[DENSE] + ms[BM25] + ms[SPLADE] + (time.perf_counter() - t) * 1000
    return ranked, ms


def rrf(lists: dict[str, list[dict]], k: int = RRF_K) -> list[dict]:
    """Each list gives a chunk 1 / (k + rank); sum and sort. Ties: better single rank, then chunk_id (stable)."""
    points, best, by_id = defaultdict(float), {}, {}
    for hits in lists.values():
        for rank, h in enumerate(hits, start=1):
            cid = h["chunk_id"]
            points[cid] += 1 / (k + rank)
            best[cid] = min(best.get(cid, rank), rank)
            by_id.setdefault(cid, h)
    return [by_id[c] for c in sorted(points, key=lambda c: (-points[c], best[c], c))]


def sanity():
    spec = json.loads((Path(__file__).parent / "sanity_questions.json").read_text())["questions"]
    rows, passed = [], defaultdict(int)
    for q in spec:
        ranked, _ = search_all(q["question"])
        row = {"id": q["id"], "question": q["question"], "expect": [q["book_id"], q["chapters"]]}
        for name in RETRIEVERS:
            top = ranked[name][:5]
            ok = any(h["book_id"] == q["book_id"] and h["chapter_n"] in q["chapters"] for h in top)
            passed[name] += ok
            row[name] = {"pass": ok, "top5": [[h["book_id"], h["chapter_n"], h["chunk_id"]] for h in top]}
        rows.append(row)
        print(f"{q['id']} {q['book_id']:16} ch{q['chapters']}  " +
              "  ".join(f"{n}:{'ok' if row[n]['pass'] else 'MISS'}" for n in RETRIEVERS) +
              f"   hybrid top1 = {ranked['hybrid'][0]['book_id']} ch{ranked['hybrid'][0]['chapter_n']}"
              f" ({ranked['hybrid'][0]['chapter'][:40]})")
    summary = {n: f"{passed[n]}/{len(spec)}" for n in RETRIEVERS}
    print("passed (right book + chapter in top 5):", summary)
    (OUT / "sanity_detail.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))


def _score(item, hits: list[dict], k: int) -> dict[str, float]:
    top = hits[:k]
    res = QuestionResult(golden_id=item.id, latency_ms=0,
                         output=PipelineOutput(answer="", contexts=[h["text"] for h in top],
                                               context_ids=[h["book_id"] for h in top]))
    return retrieval_scores(item, res)


def _mean(xs):
    return round(statistics.mean(xs), 4) if xs else None


def tune():
    items = load_golden(str(GOLDEN / "golden_mbbs_tune_v1.jsonl"))
    gmap = json.loads((GOLDEN / "golden_map.json").read_text())
    _search(next(_dense().query_embed("warm up")).tolist(), DENSE, 1)  # load models before timing
    for m in (BM25_MODEL, SPLADE_MODEL):
        next(_sparse(m).query_embed("warm up"))

    per_q, detail = [], []
    for it in items:
        cat = it.id.split("-")[0]
        ranked, ms = search_all(it.question)
        drow = {"id": it.id, "category": cat, "source_doc": it.source_doc, "question": it.question}
        for name in RETRIEVERS:
            hits = ranked[name]
            drow[name] = [[h["chunk_id"], h["book_id"]] for h in hits[:20]]
            if it.question_type == "no_answer":
                continue
            s5, s20 = _score(it, hits, 5), _score(it, hits, 20)
            row = {"id": it.id, "category": cat, "book": it.source_doc, "retriever": name, "ms": ms[name],
                   "recall@5": s5["evidence_recall"], "recall@20": s20["evidence_recall"],
                   "mrr": s20["evidence_mrr"], "doc_hit@5": s5["doc_hit"]}
            if cat == "xb":
                need = {p["book_id"] for p in gmap[it.id]["parts"]}
                row["xb_both_books@20"] = float(need <= {h["book_id"] for h in hits[:20]})
            per_q.append(row)
        detail.append(drow)

    metrics = ["recall@5", "recall@20", "mrr", "doc_hit@5"]

    def agg(rows):
        out = {m: _mean([r[m] for r in rows]) for m in metrics}
        out["n"] = len({r["id"] for r in rows})
        return out

    summary = {}
    for name in RETRIEVERS:
        rows = [r for r in per_q if r["retriever"] == name]
        summary[name] = {
            "all": agg(rows),
            "by_category": {CATEGORIES[c]: agg([r for r in rows if r["category"] == c])
                            for c in ["sim", "ex", "tab", "fig", "mp", "xb"]},
            "by_book_excl_xb": {b: agg([r for r in rows if r["book"] == b and r["category"] != "xb"]) for b in BOOKS},
            "xb_both_books@20": _mean([r["xb_both_books@20"] for r in rows if "xb_both_books@20" in r]),
            "median_ms": round(statistics.median(r["ms"] for r in rows), 1),
        }

    report = {
        "phase": 6 if TAG == "baseline" else 9, "golden_set": "golden_mbbs_tune_v1.jsonl", "split": "tune",
        "n_questions": len(items), "n_scored": len({r["id"] for r in per_q}),
        "collection": COLLECTION, "index_text": "embed_text" if TAG == "baseline" else "stamp + note + plain body", "contexts_scored": "text",
        "models": {DENSE: DENSE_MODEL, BM25: BM25_MODEL, SPLADE: SPLADE_MODEL},
        "list_depth": DEPTH, "rrf_k": RRF_K, "hybrid": "RRF(dense, bm25, splade)",
        "scorer": "eval_harness.metrics.retrieval_scores", "mrr_cutoff": 20,
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "summary": summary,
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / ("phase6_baseline_tune.json" if TAG == "baseline" else "phase9_notes_tune.json")).write_text(
        json.dumps(report, indent=2))
    (OUT / f"{TAG}_tune_detail.json").write_text(json.dumps({"per_question": per_q, "top20": detail}, indent=2))

    print(f"TUNE: {report['n_scored']} answerable of {len(items)}\n")
    print(f"{'':8}" + "".join(f"{m:>11}" for m in metrics) + f"{'xb both@20':>12}{'ms':>8}")
    for name in RETRIEVERS:
        a = summary[name]["all"]
        print(f"{name:8}" + "".join(f"{a[m]:>11.3f}" for m in metrics) +
              f"{summary[name]['xb_both_books@20']:>12.2f}{summary[name]['median_ms']:>8.0f}")
    for key, title in [("by_category", "category"), ("by_book_excl_xb", "book (xb excluded)")]:
        print(f"\nrecall@5 / recall@20 by {title}")
        groups = list(summary[DENSE][key])
        print(f"{'':8}" + "".join(f"{g[:13]:>15}" for g in groups))
        for name in RETRIEVERS:
            print(f"{name:8}" + "".join(
                f"{summary[name][key][g]['recall@5']:>9.2f}/{summary[name][key][g]['recall@20']:.2f}"
                f"{'':1}" for g in groups))
        print(f"{'n':8}" + "".join(f"{summary[DENSE][key][g]['n']:>15}" for g in groups))


if __name__ == "__main__":
    {"sanity": sanity, "tune": tune}[sys.argv[1]]()
