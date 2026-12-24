"""Phase 10: retrieval tuning on the TUNE split. Hybrid + graph walk fused with RRF (test A), then an LLM reranker on
that pool (test B). The test split is never run here.

Graph walk (free: Neo4j + code, no LLM), only over USED facts (verdict kept | fixed; REJECTED_FACT never read):
  1. SEEDS   graph terms named in the question: the question's word n-grams (6 words down to 1, longest first, no
             overlaps; plural -> singular) looked up among the entity keys that have at least one used fact. One-word
             seeds need >= 4 letters and must not be a generic word (GENERIC).
  2. WEIGHT  a term with many facts says less about where the answer is: w = 1 / log2(2 + facts of the term)
             (1 fact -> 0.63, "tuberculosis" 365 facts -> 0.12).
  3. HOP 1   every used fact touching a seed votes for the chunk it came from: + w(seed), once per seed per chunk;
             a fact joining TWO seeds adds both weights again (the chunk states how the two named things relate).
  4. HOP 2   from a seed with <= HOP2_MAX facts, its neighbours with <= HOP2_MAX facts pass on their own facts' chunks
             at HOP2_DECAY * w(seed) * w(neighbour), once per (seed, chunk).
  5. LIST    chunks by score (ties: chunk_id), top DEPTH -> the "graph" list.

Test A  rrf      RRF(dense, bm25, splade, graph), k = 60, each list depth 50 = "hybrid+graph".
                 Also reported: the Phase 6 hybrid (3 lists) and the graph list alone, scored the same way.
Test B  rerank   pool = hybrid+graph top POOL + the graph list's top GRAPH_SEATS chunks not already in it (graph
                 chunks always get a place); gpt-oss-20b reads the question and the whole pool in ONE call and returns
                 the TOP_N most useful passage numbers, best first; the rest of the pool follows in RRF order.
                 All questions are sent concurrently (WORKERS at a time).

Both on medical_mbbs_v1 (Phase 6) and medical_mbbs_notes_v1 (Phase 9). Scoring = baseline_retrieval._score (harness
retrieval_scores on chunk `text`). No-answer items are skipped, as in the harness, and are not sent to the reranker.

    uv run retrieval/fuse_rerank.py seeds     # free: which graph terms each TUNE question seeds (local check)
    uv run retrieval/fuse_rerank.py rrf       # test A, free
    uv run retrieval/fuse_rerank.py rerank    # test B, gpt-oss-20b on Modal (L4)

Outputs: results/phase10_retrieval_tune.json (metrics + settings, no book text; committable),
data/retrieval/ (questions, seeds, top-20 ids, reranker replies; git-ignored).
"""

import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for p in ("ingest", "llm", "kg"):
    sys.path.insert(0, str(ROOT / p))

import baseline_retrieval as B  # noqa: E402
from eval_harness import load_golden  # noqa: E402
from merge import norm_name, singular  # noqa: E402
from neo4j import GraphDatabase  # noqa: E402

GOLDEN = ROOT / "data" / "golden"
OUT = ROOT / "data" / "retrieval"
RESULT = ROOT / "results" / "phase10_retrieval_tune.json"
# Local defaults (RAGS/KG_basics Neo4j); the server sets these in deploy/.env
URI = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
AUTH = (os.environ.get("NEO4J_USER", "neo4j"), os.environ.get("NEO4J_PASSWORD", "password123"))
COLLECTIONS = ["medical_mbbs_v1", "medical_mbbs_notes_v1"]
DEPTH = 50
MAX_NGRAM = 6
HOP2_MAX = 50
HOP2_DECAY = 0.3
POOL = 20
GRAPH_SEATS = 3
TOP_N = 10
WORKERS = 32
MAX_TOKENS = 1500
GENERIC = {"disease", "diseases", "death", "infection", "treatment", "patient", "patients", "cause", "causes", "sign",
           "signs", "symptom", "symptoms", "test", "tests", "drug", "drugs", "body", "case", "cases", "type", "types",
           "age", "time", "level", "use", "rate", "risk", "effect", "effects", "management", "diagnosis", "child",
           "children", "people", "person", "man", "woman", "women", "health", "normal", "common", "most", "which",
           "what", "when", "where", "used", "given", "seen", "found", "called", "describe", "name", "list", "main",
           "tumour", "skin", "eye", "ear", "nose", "throat", "head", "face", "blood", "water", "food", "pain", "fever",
           # everyday words seen as seeds in the first seed check (2026-12-03), not medical terms
           "colour", "color", "light", "life", "group", "work", "balance", "medical", "india", "state", "history",
           "pink", "cold", "dose", "population", "virus"}
FACT_TYPES = None  # filled from kg/extract.RELATIONS


# ---------- graph walk ----------

@cache
def _driver():
    return GraphDatabase.driver(URI, auth=AUTH)


@cache
def graph_index() -> tuple[dict, dict]:
    """-> (entity key -> number of used facts, lookup form -> entity key). Only entities with >= 1 used fact."""
    global FACT_TYPES
    from extract import RELATIONS
    FACT_TYPES = list(RELATIONS)
    with _driver().session() as s:
        rows = s.run("MATCH (e:MbbsEntity)-[r]-(:MbbsEntity) WHERE type(r) IN $rels "
                     "RETURN e.key AS k, count(r) AS n", rels=FACT_TYPES).data()
    deg = {r["k"]: r["n"] for r in rows}
    lookup = {k: k for k in deg}  # keys are already normalised names (merge.norm_name); plurals handled in seeds()
    return deg, lookup


def weight(n_facts: int) -> float:
    return 1 / math.log2(2 + n_facts)


def seeds(question: str) -> list[str]:
    deg, lookup = graph_index()
    words = re.findall(r"[a-z0-9][a-z0-9'\-]*", norm_name(question))
    taken, found = [False] * len(words), []
    for n in range(min(MAX_NGRAM, len(words)), 0, -1):
        for i in range(len(words) - n + 1):
            if any(taken[i:i + n]):
                continue
            phrase = words[i:i + n]
            forms = [" ".join(phrase)] + [" ".join(phrase[:-1] + [sg]) for sg in singular(phrase[-1])]
            key = next((lookup[f] for f in forms if f in lookup), None)
            if key is None:
                continue
            if n == 1 and (len(phrase[0]) < 4 or phrase[0] in GENERIC or key in GENERIC):
                continue
            taken[i:i + n] = [True] * n
            if key not in found:
                found.append(key)
    return found


def graph_list(question: str, k: int = DEPTH) -> tuple[list[str], list[str]]:
    """-> (chunk ids ranked by graph score, seeds)."""
    deg, _ = graph_index()
    sd = seeds(question)
    if not sd:
        return [], sd
    score, voted = defaultdict(float), set()
    seedset = set(sd)
    with _driver().session() as s:
        rows = s.run("UNWIND $seeds AS sk MATCH (a:MbbsEntity {key: sk})-[r]-(b:MbbsEntity) WHERE type(r) IN $rels "
                     "RETURN sk, b.key AS nb, r.chunk_id AS cid", seeds=sd, rels=FACT_TYPES).data()
        hop2_from = defaultdict(set)
        for r in rows:
            sk, nb, cid = r["sk"], r["nb"], r["cid"]
            if (sk, cid) not in voted:
                score[cid] += weight(deg[sk])
                voted.add((sk, cid))
            if nb in seedset and nb != sk:
                score[cid] += (weight(deg[sk]) + weight(deg[nb])) / 2  # each direction counted once per side
            elif deg[sk] <= HOP2_MAX and deg.get(nb, 0) <= HOP2_MAX:
                hop2_from[nb].add(sk)
        if hop2_from:
            rows2 = s.run("UNWIND $nbs AS nk MATCH (b:MbbsEntity {key: nk})-[r]-(:MbbsEntity) WHERE type(r) IN $rels "
                          "RETURN nk, r.chunk_id AS cid", nbs=list(hop2_from), rels=FACT_TYPES).data()
            for r in rows2:
                for sk in hop2_from[r["nk"]]:
                    if ("h2", sk, r["cid"]) not in voted:
                        score[r["cid"]] += HOP2_DECAY * weight(deg[sk]) * weight(deg[r["nk"]])
                        voted.add(("h2", sk, r["cid"]))
    ranked = sorted(score, key=lambda c: (-score[c], c))[:k]
    return ranked, sd


# ---------- retrieval lists ----------

@cache
def chunks_by_id() -> dict:
    import pilot as P
    return {c["chunk_id"]: c for c in P.load_chunks()}


def as_hits(ids: list[str]) -> list[dict]:
    by = chunks_by_id()
    return [{"chunk_id": i, "book_id": by[i]["book_id"], "text": by[i]["text"]} for i in ids]


def lists_for(question: str, collection: str) -> dict:
    B.COLLECTION = collection  # baseline_retrieval._search reads its module global
    ranked, _ = B.search_all(question)
    g_ids, sd = graph_list(question)
    graph = as_hits(g_ids)
    fused = B.rrf({"dense": ranked["dense"], "bm25": ranked["bm25"], "splade": ranked["splade"], "graph": graph})
    return {"hybrid": ranked["hybrid"], "graph": graph, "hybrid+graph": fused, "seeds": sd}


def rerank_pool(lists: dict) -> list[dict]:
    pool = list(lists["hybrid+graph"][:POOL])
    have = {h["chunk_id"] for h in pool}
    extra = [h for h in lists["graph"] if h["chunk_id"] not in have][:GRAPH_SEATS]
    return pool + extra


# ---------- scoring ----------

def score_rows(items, hits_of: dict, gmap: dict, name: str) -> list[dict]:
    rows = []
    for it in items:
        if it.question_type == "no_answer":
            continue
        hits = hits_of[it.id]
        s5, s20 = B._score(it, hits, 5), B._score(it, hits, 20)
        cat = it.id.split("-")[0]
        row = {"id": it.id, "category": cat, "book": it.source_doc, "retriever": name,
               "recall@5": s5["evidence_recall"], "recall@20": s20["evidence_recall"], "mrr": s20["evidence_mrr"],
               "doc_hit@5": s5["doc_hit"]}
        if cat == "xb":
            need = {p["book_id"] for p in gmap[it.id]["parts"]}
            row["xb_both_books@5"] = float(need <= {h["book_id"] for h in hits[:5]})
            row["xb_both_books@20"] = float(need <= {h["book_id"] for h in hits[:20]})
        rows.append(row)
    return rows


def summarise(rows: list[dict]) -> dict:
    metrics = ["recall@5", "recall@20", "mrr", "doc_hit@5"]

    def agg(rs):
        out = {m: B._mean([r[m] for r in rs]) for m in metrics}
        out["n"] = len(rs)
        return out
    return {"all": agg(rows),
            "by_category": {B.CATEGORIES[c]: agg([r for r in rows if r["category"] == c])
                            for c in ["sim", "ex", "tab", "fig", "mp", "xb"]},
            "by_book_excl_xb": {b: agg([r for r in rows if r["book"] == b and r["category"] != "xb"])
                                for b in B.BOOKS},
            "xb_both_books@5": B._mean([r["xb_both_books@5"] for r in rows if "xb_both_books@5" in r]),
            "xb_both_books@20": B._mean([r["xb_both_books@20"] for r in rows if "xb_both_books@20" in r])}


def print_table(title: str, summ: dict):
    print(f"\n{title}")
    print(f"{'':22}{'recall@5':>10}{'recall@20':>11}{'mrr':>8}{'xb both@5':>11}{'xb both@20':>12}")
    for name, s in summ.items():
        a = s["all"]
        print(f"{name:22}{a['recall@5']:>10.3f}{a['recall@20']:>11.3f}{a['mrr']:>8.3f}"
              f"{s['xb_both_books@5']:>11.2f}{s['xb_both_books@20']:>12.2f}")
    cats = list(next(iter(summ.values()))["by_category"])
    print("  recall@5 by category: " + " | ".join(f"{c}" for c in cats))
    for name, s in summ.items():
        print(f"  {name:20}" + "".join(f"{s['by_category'][c]['recall@5']:>9.2f}" for c in cats))


def save(key: str, value):
    r = json.loads(RESULT.read_text()) if RESULT.exists() else {"phase": 10}
    r[key] = value
    RESULT.parent.mkdir(exist_ok=True)
    RESULT.write_text(json.dumps(r, indent=2))


def settings() -> dict:
    return {"golden_set": "golden_mbbs_tune_v1.jsonl", "split": "tune", "collections": COLLECTIONS,
            "list_depth": DEPTH, "rrf_k": B.RRF_K, "fused": "RRF(dense, bm25, splade, graph)",
            "graph": {"facts": "used only (kept | fixed)", "max_ngram": MAX_NGRAM, "weight": "1/log2(2+facts)",
                      "hop2_max_facts": HOP2_MAX, "hop2_decay": HOP2_DECAY, "generic_words": len(GENERIC)},
            "scorer": "eval_harness.metrics.retrieval_scores on chunk text", "mrr_cutoff": 20}


def tune_items():
    return load_golden(str(GOLDEN / "golden_mbbs_tune_v1.jsonl")), json.loads((GOLDEN / "golden_map.json").read_text())


# ---------- modes ----------

def seeds_check():
    items, gmap = tune_items()
    deg, _ = graph_index()
    rows, n_with = [], 0
    for it in items:
        sd = seeds(it.question)
        n_with += bool(sd)
        ev = {c for p in gmap.get(it.id, {}).get("parts", []) for c in p["chunk_ids"]}
        g_ids, _ = graph_list(it.question)
        hit = sorted(g_ids.index(c) + 1 for c in ev if c in g_ids)
        rows.append({"id": it.id, "question": it.question, "seeds": [[s, deg[s]] for s in sd],
                     "graph_list": len(g_ids), "evidence_ranks_in_graph_list": hit})
        print(f"{it.id:10} seeds={[f'{s}({deg[s]})' for s in sd]}  list={len(g_ids)}  evidence ranks={hit}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "seeds_tune.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    print(f"\n{n_with}/{len(items)} questions have >= 1 seed")


def rrf_test():
    items, gmap = tune_items()
    B._search(next(B._dense().query_embed("warm up")).tolist(), B.DENSE, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    out, detail = {}, {}
    for col in COLLECTIONS:
        per = {it.id: lists_for(it.question, col) for it in items}
        summ = {}
        for name in ["hybrid", "graph", "hybrid+graph"]:
            rows = score_rows(items, {k: v[name] for k, v in per.items()}, gmap, name)
            summ[name] = summarise(rows)
            detail[f"{col}:{name}"] = rows
        out[col] = summ
        detail[f"{col}:top20"] = {k: {n: [h["chunk_id"] for h in v[n][:20]] for n in ["hybrid", "graph", "hybrid+graph"]}
                                  | {"seeds": v["seeds"]} for k, v in per.items()}
        print_table(f"TEST A on {col} (53 answerable TUNE questions)", summ)
    save("settings", settings())
    save("test_a_rrf", {"run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "results": out})
    (OUT / "test_a_detail.json").write_text(json.dumps(detail, indent=1))


RERANK_SYSTEM = (
    "You rank textbook passages for a medical student's question. Read the question and every numbered passage. "
    "Return the numbers of the {n} passages most useful for answering it, most useful first. A passage is useful when "
    "it states facts that answer the question or one part of it. If the question has several parts or asks about "
    "more than one topic, make sure each part has its best passage near the top. Judge only by the passages' content.")


def rerank_schema(n_pool: int, n: int) -> dict:
    return {"type": "object", "additionalProperties": False, "required": ["ranking"],
            "properties": {"ranking": {"type": "array", "minItems": n, "maxItems": n,
                                       "items": {"type": "integer", "enum": list(range(1, n_pool + 1))}}}}


def rerank_call(cl, model: str, question: str, pool: list[dict]) -> dict:
    by = chunks_by_id()
    n = min(TOP_N, len(pool))
    blocks = "\n\n".join(f"[{i}] {by[h['chunk_id']]['embed_text']}" for i, h in enumerate(pool, start=1))
    t = time.perf_counter()
    r = cl.chat.completions.create(
        model=model, temperature=0, max_tokens=MAX_TOKENS, reasoning_effort="low",
        response_format={"type": "json_schema", "json_schema": {"name": "ranking", "schema": rerank_schema(len(pool), n)}},
        messages=[{"role": "system", "content": RERANK_SYSTEM.format(n=n)},
                  {"role": "user", "content": f"Question: {question}\n\nPassages:\n\n{blocks}\n\nQuestion: {question}"}])
    raw = r.choices[0].message.content or ""
    try:
        nums = json.loads(raw)["ranking"]
        ok = True
    except Exception:
        nums, ok = [int(x) for x in re.findall(r"\d+", raw)], False
    order, seen = [], set()
    for x in nums:  # dedupe, keep valid numbers only
        if 1 <= x <= len(pool) and x not in seen:
            order.append(x)
            seen.add(x)
    ranked = [pool[i - 1] for i in order] + [h for i, h in enumerate(pool, start=1) if i not in seen]
    return {"ranked": ranked, "order": order, "json_ok": ok, "finish": r.choices[0].finish_reason,
            "tokens_in": r.usage.prompt_tokens, "tokens_out": r.usage.completion_tokens,
            "latency_s": round(time.perf_counter() - t, 2)}


def rerank_test(graph: bool = True):
    """graph=True: test B (hybrid+graph pool). graph=False: test C, the hybrid top POOL+GRAPH_SEATS (same pool size)."""
    import pilot as P
    from modal_llm import MODELS, usage
    items, gmap = tune_items()
    ans = [it for it in items if it.question_type != "no_answer"]
    B._search(next(B._dense().query_embed("warm up")).tolist(), B.DENSE, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    since = time.time()
    jobs = []
    for col in COLLECTIONS:
        for it in ans:
            lists = lists_for(it.question, col)
            jobs.append((col, it, lists, rerank_pool(lists) if graph else list(lists["hybrid"][:POOL + GRAPH_SEATS])))
    print(f"1. pools ready: {len(jobs)} (2 collections x {len(ans)} answerable), pool size "
          f"median {statistics.median(len(j[3]) for j in jobs)}", flush=True)
    boot_s = P.warm("gptoss")
    cl, model = P.client("gptoss"), P.E["GPTOSS_MODEL"]
    t0 = time.perf_counter()
    with ThreadPoolExecutor(WORKERS) as pool:
        replies = list(pool.map(lambda j: rerank_call(cl, model, j[1].question, j[3]), jobs))
    wall = time.perf_counter() - t0
    print(f"2. {len(jobs)} reranker calls in {wall:.0f}s ({WORKERS} at a time)", flush=True)

    out, detail = {}, {"replies": []}
    for col in COLLECTIONS:
        sel = [(j, r) for j, r in zip(jobs, replies) if j[0] == col]
        rr = "hybrid+graph+rerank" if graph else "hybrid+rerank"
        hits = {"hybrid+graph": {j[1].id: j[2]["hybrid+graph"] for j, _ in sel},
                rr: {j[1].id: r["ranked"] for j, r in sel},
                "hybrid": {j[1].id: j[2]["hybrid"] for j, _ in sel}}
        summ = {}
        for name in (["hybrid", "hybrid+graph", rr] if graph else ["hybrid", rr]):
            rows = score_rows(ans, hits[name], gmap, name)
            summ[name] = summarise(rows)
            detail[f"{col}:{name}"] = rows
        out[col] = summ
        detail["replies"] += [{"collection": col, "id": j[1].id, "pool": [h["chunk_id"] for h in j[3]],
                               **{k: v for k, v in r.items() if k != "ranked"}} for j, r in sel]
        print_table(f"TEST {'B' if graph else 'C'} on {col} (53 answerable TUNE questions)", summ)
    (OUT / ("test_b_detail.json" if graph else "test_c_detail.json")).write_text(json.dumps(detail, indent=1))

    for u in usage(since - 60):  # stop the GPU now instead of paying for the idle window
        if u["model"] == "gptoss" and u["running"]:
            subprocess.run(["uv", "run", "modal", "container", "stop", "-y", u["task"]], capture_output=True)
    time.sleep(5)
    cost = [u for u in usage(since - 60) if u["model"] == "gptoss"]
    m = MODELS["gptoss"]
    lat = [r["latency_s"] for r in replies]
    run = {"run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "reranker": {"model": m["repo"], "revision": m["revision"], "gpu": m["gpu"], "temperature": 0,
                        "reasoning_effort": "low", "max_tokens": MAX_TOKENS, "pool": (f"hybrid+graph top {POOL} + graph top {GRAPH_SEATS} not in it"
                                                       if graph else f"hybrid top {POOL + GRAPH_SEATS} (no graph)"), "top_n": TOP_N, "passage_text": "embed_text (stamp + plain body)",
                        "workers": WORKERS, "calls": len(jobs)},
           "json_ok": sum(r["json_ok"] for r in replies), "finish_length": sum(r["finish"] == "length" for r in replies),
           "short_rankings": sum(len(r["order"]) < min(TOP_N, len(j[3])) for j, r in zip(jobs, replies)),
           "tokens_in_mean": round(statistics.mean(r["tokens_in"] for r in replies)),
           "tokens_out_mean": round(statistics.mean(r["tokens_out"] for r in replies)),
           "latency_s_median": statistics.median(lat), "latency_s_max": max(lat), "wall_s": round(wall),
           "cold_start_s": round(boot_s), "gpu_usd": round(sum(u["gpu_usd"] for u in cost), 4),
           "containers": [{k: v for k, v in u.items() if k != "start"} for u in cost], "results": out}
    save("settings", settings())
    save("test_b_rerank" if graph else "test_c_rerank_nograph", run)
    print(json.dumps({k: v for k, v in run.items() if k not in ("results", "containers")}, indent=1))


if __name__ == "__main__":
    {"seeds": seeds_check, "rrf": rrf_test, "rerank": rerank_test,
     "rerank_nograph": lambda: rerank_test(graph=False)}[sys.argv[1]]()
