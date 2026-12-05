"""Phase 13 step 1: retrieval-only test of query refinement (subqueries), before the agent is built.

His request (2026-12-05): when the router says "in scope", refine the question into subqueries for better retrieval.
Open question: how many? Four variants, measured on the same questions in one run (paired, so reranker noise
can't fake a difference):

    orig        the Phase 10 pipeline as is: question -> hybrid + graph (RRF) -> top 20 + 3 graph seats -> rerank
    orig+1      the question + exactly 1 refined query
    orig+upto3  the question + 1 to 3 refined queries (the model decides: one per part / book the question needs)
    orig+3      the question + exactly 3 refined queries

For the three refined variants:
    1. REFINE   gpt-oss-20b (one JSON-schema call, temp 0, reasoning low) writes the queries, each with a book
                (any | park_psm | khurana_ophthal | dhingra_ent | bardale_fmt). It sees only the question and the
                four books' subjects. Prompt written once, before the run, not tuned.
    2. SEARCH   the ORIGINAL question keeps its Phase 10 list (dense + BM25 + SPLADE + graph, RRF, depth 50);
                each refined query gets the same four lists filtered to its book (crag.search_filtered), depth 50.
    3. FUSE     RRF over the per-query lists (original = one vote, each refined query = one vote), k = 60
                -> top 20 + the original's graph top 3 not already in it = pool of 23 (same size as Phase 10).
    4. RERANK   the Phase 10 reranker (fuse_rerank.rerank_call), unchanged, judging against the ORIGINAL question.

Scores (harness retrieval_scores on chunk text, as Phase 10): recall@5, MRR (cut 20), pool recall (evidence anywhere
in the 23), cross-book both books in top 5; plus per-question up/down vs orig. No answers, no judge.

Questions: the answerable items of golden_mbbs_tune_v1 (60) + golden_mbbs_crag_tune_v1 (21) = 67 of 81
(no-answer items have no evidence to find, as in the harness). The test split is never run.

Every step is logged (agent/tracelog.py): refine -> each search -> fuse -> rerank -> score, per question per variant.

    uv run agent/subquery_test.py smoke    # 3 questions, all 4 variants, leaves the GPU warm
    uv run agent/subquery_test.py tune     # 67 questions, all 4 variants, stops the GPU at the end

Outputs: results/phase13_agent_tune.json["step1_subqueries"] (settings, metrics, cost; no text; committable);
data/agent/traces/step1_<mode>.jsonl (every event) + step1_<mode>.md (readable per question); git-ignored.
"""

import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for p in ("answer", "llm", "retrieval", "ingest", "kg", "agent"):
    sys.path.insert(0, str(ROOT / p))

import answer as A  # noqa: E402  (imports pilot first)
import crag as C  # noqa: E402
import pilot as P  # noqa: E402
import fuse_rerank as F  # noqa: E402
import baseline_retrieval as B  # noqa: E402
from eval_harness import load_golden  # noqa: E402
from modal_llm import MODELS  # noqa: E402
from tracelog import Trace  # noqa: E402

GOLDEN = ROOT / "data" / "golden"
SETS = ["golden_mbbs_tune_v1.jsonl", "golden_mbbs_crag_tune_v1.jsonl"]
RESULT = ROOT / "results" / "phase13_agent_tune.json"
TRACES = ROOT / "data" / "agent" / "traces"
COLLECTION = "medical_mbbs_notes_v1"
WORKERS = 32
HARD_STOP = 2.00          # whole Phase 13 (his OK, 2026-12-05)
STEP_ESTIMATE = 0.40      # refuse to start if phase spend + this would pass the hard stop
SMOKE_IDS = ["sim-kh-02", "xb-03", "xb-h04"]

VARIANTS = {
    "orig": None,
    "orig+1": (1, 1, "Write exactly 1 search query."),
    "orig+upto3": (1, 3, "Write 1 to 3 search queries: one for each distinct part of the question or each book it "
                         "needs. A simple question about one fact needs only 1."),
    "orig+3": (3, 3, "Write exactly 3 search queries. If the question has fewer than 3 parts, use the rest for other "
                     "ways a textbook would name or cover the asked facts."),
}

REFINE_SYSTEM = """You turn a medical student's question into search queries for four textbooks:
""" + "\n".join(f"- {k}: {v}" for k, v in C.BOOKS.items()) + """
The question itself is also searched exactly as written, so do not just copy it. {count}
Each query is a few medical words, in the terms a textbook would use. For each query pick the one book that would
cover it, or "any" if unsure."""


def refine_schema(lo: int, hi: int) -> dict:
    s = json.loads(json.dumps(C.REWRITE_SCHEMA))
    s["properties"]["searches"]["minItems"], s["properties"]["searches"]["maxItems"] = lo, hi
    return s


def refine(cl, model: str, question: str, variant: str) -> dict:
    lo, hi, count = VARIANTS[variant]
    t = time.perf_counter()
    r = cl.chat.completions.create(
        model=model, temperature=0, max_tokens=800, reasoning_effort="low",
        response_format={"type": "json_schema", "json_schema": {"name": "searches", "schema": refine_schema(lo, hi)}},
        messages=[{"role": "system", "content": REFINE_SYSTEM.format(count=count)},
                  {"role": "user", "content": f"Question: {question}"}])
    try:
        searches = json.loads(r.choices[0].message.content or "")["searches"][:hi]
        ok = len(searches) >= lo
    except Exception:  # unreadable reply: fall back to the original question alone (logged)
        searches, ok = [], False
    return {"searches": searches, "json_ok": ok, "s": round(time.perf_counter() - t, 2),
            "tokens_in": r.usage.prompt_tokens, "tokens_out": r.usage.completion_tokens}


def build_pool(lists: dict, searches: list[dict]) -> tuple[list[dict], list[dict]]:
    """-> (pool of 23, per-search info). No searches = the Phase 10 pool exactly."""
    if not searches:
        return F.rerank_pool(lists), []
    votes, info = {"orig": lists["hybrid+graph"][:F.DEPTH]}, []
    for i, s in enumerate(searches):
        t = time.perf_counter()
        hits = C.search_filtered(s["query"], s["book"], k=F.DEPTH)
        votes[f"q{i + 1}"] = hits
        info.append({"query": s["query"], "book": s["book"], "n": len(hits),
                     "top10": [h["chunk_id"] for h in hits[:10]], "ms": round((time.perf_counter() - t) * 1000)})
    fused = B.rrf(votes)
    pool = list(fused[:F.POOL])
    have = {h["chunk_id"] for h in pool}
    pool += [h for h in lists["graph"] if h["chunk_id"] not in have][:F.GRAPH_SEATS]
    return pool, info


def evidence_ids(gmap: dict, qid: str) -> set:
    return {c for p in gmap[qid]["parts"] for c in p["chunk_ids"]}


def score(it, gmap, pool, ranked) -> dict:
    s5, s20 = B._score(it, ranked, 5), B._score(it, ranked, 20)
    row = {"recall@5": s5["evidence_recall"], "mrr": s20["evidence_mrr"],
           "pool_recall": B._score(it, pool, len(pool))["evidence_recall"]}
    if it.id.startswith("xb"):
        need = {p["book_id"] for p in gmap[it.id]["parts"]}
        row["xb_both@5"] = float(need <= {h["book_id"] for h in ranked[:5]})
    ev = evidence_ids(gmap, it.id)
    row["evidence_ranks"] = [i + 1 for i, h in enumerate(ranked) if h["chunk_id"] in ev]
    return row


def load_result() -> dict:
    return json.loads(RESULT.read_text()) if RESULT.exists() else {"phase": 13}


def save(key, value):
    r = load_result()
    r[key] = value
    RESULT.parent.mkdir(exist_ok=True)
    RESULT.write_text(json.dumps(r, indent=2))


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.mean(xs), 4) if xs else None


def summary(items, rows: dict) -> dict:
    out = {}
    cats = ["sim", "ex", "tab", "fig", "mp", "xb", "rw"]
    for v in VARIANTS:
        rs = [rows[(it.id, v)] for it in items]
        d = {m: mean([r[m] for r in rs]) for m in ["recall@5", "mrr", "pool_recall"]}
        d["xb_both@5"] = mean([r.get("xb_both@5") for r in rs])
        d["recall@5_by_category"] = {c: mean([rows[(it.id, v)]["recall@5"] for it in items if it.id.split("-")[0] == c])
                                     for c in cats}
        d["n_by_category"] = {c: sum(it.id.split("-")[0] == c for it in items) for c in cats}
        if v != "orig":
            base = [rows[(it.id, "orig")] for it in items]
            d["vs_orig_recall@5"] = {"up": sum(r["recall@5"] > b["recall@5"] for r, b in zip(rs, base)),
                                     "down": sum(r["recall@5"] < b["recall@5"] for r, b in zip(rs, base))}
            d["vs_orig_mrr"] = {"up": sum(r["mrr"] > b["mrr"] + 1e-9 for r, b in zip(rs, base)),
                                "down": sum(r["mrr"] < b["mrr"] - 1e-9 for r, b in zip(rs, base))}
        out[v] = d
    return out


def write_readable(path: Path, items, refs: dict, infos: dict, rows: dict):
    lines = ["# Phase 13 step 1 trace (readable). Git-ignored: holds questions and queries.\n"]
    for it in items:
        lines.append(f"## {it.id}: {it.question}\n")
        for v in VARIANTS:
            r = rows[(it.id, v)]
            lines.append(f"- **{v}**: recall@5 {r['recall@5']:.2f}, pool {r['pool_recall']:.2f}, "
                         f"evidence ranks {r['evidence_ranks'] or 'none in pool'}")
            if v != "orig":
                rf = refs[(it.id, v)]
                for s in infos[(it.id, v)]:
                    lines.append(f"    - `{s['query']}` → {s['book']}")
                if not rf["json_ok"]:
                    lines.append("    - (refine reply unreadable: original question only)")
        lines.append("")
    path.write_text("\n".join(lines))


def run(mode: str):
    items = [it for s in SETS for it in load_golden(str(GOLDEN / s))]
    items = [it for it in items if it.question_type != "no_answer"]
    if mode == "smoke":
        items = [it for it in items if it.id in SMOKE_IDS]
    gmap = json.loads((GOLDEN / "golden_map.json").read_text())
    if "started_at" not in load_result():
        save("started_at", time.time())
    t0 = load_result()["started_at"]
    spent = A.gpu_spent(t0 - 60)
    phase_spent = spent["gptoss"] + spent["qwen"]
    print(f"0. {len(items)} answerable questions x {len(VARIANTS)} variants ({mode}); "
          f"phase GPU so far ${phase_spent:.3f} of ${HARD_STOP}", flush=True)
    if phase_spent + STEP_ESTIMATE > HARD_STOP:
        sys.exit("   projected spend would pass the hard stop: not started")

    run_id = f"step1_{mode}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}"
    trace_path = TRACES / f"step1_{mode}.jsonl"
    trace_path.unlink(missing_ok=True)
    tr = Trace(trace_path, run_id)

    # 1. original question lists (local, fast)
    B.COLLECTION = C.COLLECTION = COLLECTION
    t = time.perf_counter()
    lists = {}
    for it in items:
        ts = time.perf_counter()
        lists[it.id] = F.lists_for(it.question, COLLECTION)
        tr.log(it.id, "search", "original_lists", seeds=lists[it.id]["seeds"],
               top10=[h["chunk_id"] for h in lists[it.id]["hybrid+graph"][:10]],
               ms=round((time.perf_counter() - ts) * 1000))
    print(f"1. original lists for {len(items)} questions in {time.perf_counter() - t:.0f}s", flush=True)

    # 2. refine: every (question, refined variant) concurrently
    boot_s = P.warm("gptoss")
    cl, model = P.client("gptoss"), P.E["GPTOSS_MODEL"]
    jobs = [(it, v) for it in items for v in VARIANTS if v != "orig"]
    t = time.perf_counter()
    with ThreadPoolExecutor(WORKERS) as ex:
        refs = dict(zip([(it.id, v) for it, v in jobs], ex.map(lambda j: refine(cl, model, j[0].question, j[1]), jobs)))
    w_refine = time.perf_counter() - t
    for (qid, v), rf in refs.items():
        tr.log(qid, "refine", "subqueries", variant=v, searches=rf["searches"], json_ok=rf["json_ok"],
               decision=f"{len(rf['searches'])} refined quer{'y' if len(rf['searches']) == 1 else 'ies'}",
               s=rf["s"], tokens_in=rf["tokens_in"], tokens_out=rf["tokens_out"])
    print(f"2. {len(jobs)} refine calls in {w_refine:.0f}s", flush=True)

    # 3. searches + fuse -> pools (local)
    t = time.perf_counter()
    pools, infos = {}, {}
    for it in items:
        for v in VARIANTS:
            searches = [] if v == "orig" else refs[(it.id, v)]["searches"]
            pools[(it.id, v)], infos[(it.id, v)] = build_pool(lists[it.id], searches)
            for s in infos[(it.id, v)]:
                tr.log(it.id, "search", "refined_query", variant=v, **s)
            ev = evidence_ids(gmap, it.id)
            tr.log(it.id, "fuse", "pool", variant=v, pool=[h["chunk_id"] for h in pools[(it.id, v)]],
                   votes=1 + len(searches), evidence_in_pool=sum(h["chunk_id"] in ev for h in pools[(it.id, v)]))
    print(f"3. {len(pools)} pools built in {time.perf_counter() - t:.0f}s", flush=True)

    # 4. rerank: every (question, variant) concurrently, always against the ORIGINAL question
    keys = [(it, v) for it in items for v in VARIANTS]
    t = time.perf_counter()
    with ThreadPoolExecutor(WORKERS) as ex:
        rr = dict(zip([(it.id, v) for it, v in keys],
                      ex.map(lambda k: F.rerank_call(cl, model, k[0].question, pools[(k[0].id, k[1])]), keys)))
    w_rerank = time.perf_counter() - t
    print(f"4. {len(keys)} rerank calls in {w_rerank:.0f}s", flush=True)

    # 5. score + log
    rows = {}
    for it, v in keys:
        r = rr[(it.id, v)]
        tr.log(it.id, "rerank", "rank", variant=v, order=r["order"], top5=[h["chunk_id"] for h in r["ranked"][:5]],
               json_ok=r["json_ok"], finish=r["finish"], s=r["latency_s"], tokens_in=r["tokens_in"],
               tokens_out=r["tokens_out"])
        rows[(it.id, v)] = score(it, gmap, pools[(it.id, v)], r["ranked"])
        tr.log(it.id, "score", "retrieval", variant=v, **rows[(it.id, v)])

    if mode == "tune":
        A.stop("gptoss", t0 - 60)  # phase start: also catches a container kept warm by the smoke run
        time.sleep(5)
    after = A.gpu_spent(t0 - 60)
    cost = {"gptoss": round(after["gptoss"] - spent["gptoss"], 4), "phase_total": round(after["gptoss"] + after["qwen"], 4),
            "containers": after["containers"]}
    summ = summary(items, rows)

    print(f"\n{'':12}{'recall@5':>10}{'MRR':>8}{'pool':>8}{'xb both@5':>11}{'r@5 up/down':>13}")
    for v, d in summ.items():
        ud = d.get("vs_orig_recall@5")
        print(f"{v:12}{d['recall@5']:>10.3f}{d['mrr']:>8.3f}{d['pool_recall']:>8.3f}"
              f"{(d['xb_both@5'] if d['xb_both@5'] is not None else float('nan')):>11.2f}"
              f"{(f'{ud['up']}/{ud['down']}' if ud else '-'):>13}")
    print("recall@5 by category: " + "  ".join(f"{c}({n})" for c, n in summ["orig"]["n_by_category"].items()))
    for v, d in summ.items():
        print(f"  {v:12}" + "".join(f"{(x if x is not None else float('nan')):>8.2f}"
                                    for x in d["recall@5_by_category"].values()))
    n_q = {v: [len(refs[(it.id, v)]["searches"]) for it in items] for v in VARIANTS if v != "orig"}
    books = {v: sum(s["book"] != "any" for it in items for s in refs[(it.id, v)]["searches"]) for v in n_q}
    print(f"refined queries per question (mean): " + ", ".join(f"{v} {statistics.mean(n):.2f}" for v, n in n_q.items()))
    print(f"GPU this step ${cost['gptoss']:.3f}, phase total ${cost['phase_total']:.3f} of ${HARD_STOP} (cold start {boot_s:.0f}s)")

    write_readable(TRACES / f"step1_{mode}.md", items, refs, infos, rows)
    m = MODELS["gptoss"]
    lat = [r["latency_s"] for r in rr.values()]
    save(f"step1_subqueries_{mode}", {
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "run_id": run_id,
        "questions": len(items), "sets": SETS, "split": "tune",
        "settings": {"collection": COLLECTION, "model": m["repo"], "revision": m["revision"], "gpu": m["gpu"],
                     "temperature": 0, "reasoning_effort": "low", "refine_prompt": REFINE_SYSTEM,
                     "variants": {k: (None if v is None else {"min": v[0], "max": v[1], "count_rule": v[2]})
                                  for k, v in VARIANTS.items()},
                     "list_depth": F.DEPTH, "rrf_k": B.RRF_K, "pool": f"fused top {F.POOL} + original graph top "
                     f"{F.GRAPH_SEATS} not in it", "reranker": "fuse_rerank.rerank_call vs the original question",
                     "scorer": "harness retrieval_scores on chunk text; MRR cut 20", "workers": WORKERS},
        "results": summ,
        "per_question": {f"{qid}|{v}": {k: x for k, x in r.items()} for (qid, v), r in rows.items()},
        "refine": {"json_ok": sum(r["json_ok"] for r in refs.values()), "calls": len(refs),
                   "queries_per_question_mean": {v: round(statistics.mean(n), 2) for v, n in n_q.items()},
                   "queries_with_book_filter": books,
                   "tokens_in_mean": round(statistics.mean(r["tokens_in"] for r in refs.values())),
                   "tokens_out_mean": round(statistics.mean(r["tokens_out"] for r in refs.values())),
                   "wall_s": round(w_refine)},
        "rerank": {"json_ok": sum(r["json_ok"] for r in rr.values()), "calls": len(rr),
                   "finish_length": sum(r["finish"] == "length" for r in rr.values()),
                   "latency_s_median": statistics.median(lat), "wall_s": round(w_rerank)},
        "cold_start_s": round(boot_s), "gpu_usd": cost["gptoss"], "phase_gpu_usd": cost["phase_total"], "containers": cost["containers"]})
    print(f"trace: {trace_path}  ({len(tr.events())} events)")


if __name__ == "__main__":
    run(sys.argv[1])
