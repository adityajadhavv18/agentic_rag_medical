"""Phase 12: Corrective RAG (LLM only, no classifier: his choice 2026-12-03) between retrieval and the answer.

    question -> hybrid + graph pool (Phase 10) -> GRADED rerank: the same gpt-oss-20b reranker call also grades its
                own top 5 together: enough | partial | none
      enough            -> answer from the top 5 (exactly the Phase 11 path)
      partial | none    -> ONE corrective round:
           1. gpt-oss rewrites the question into 1-3 short searches (one per part, plain medical words), each with an
              optional book (any | park_psm | khurana_ophthal | dhingra_ent | bardale_fmt); it sees the question and
              the stamps of what was already found, never the passages' text
           2. each search: dense + BM25 + SPLADE (+ graph walk), filtered to its book, RRF -> top PER_SEARCH new chunks
           3. new pool = the current top 5 (KEPT, never dropped: cricket 3f) + the new chunks -> graded rerank again
           4. new grade none -> reply the no-answer line without generating; else answer from the new top 5
No web search: the app covers the four books only.

Paired comparison in ONE run (so reranker noise can't fake a difference): every question gets the BASELINE answer
from its first graded top 5; questions where CRAG fired also get the CRAG answer. Unchanged questions keep the same
answer and scores. Both are judged by Qwen3-32B exactly as Phase 11 (harness score_run + correctness).
The graded rerank's own top 5 is also scored for retrieval and compared with Phase 10 test B on the same 53 answerable
TUNE questions (the grade must not make the ranking worse; otherwise a separate grading call replaces it).

Questions: golden_mbbs_tune_v1 (60) + golden_mbbs_crag_tune_v1 (15: 8 reworded rw-, 7 near-miss no-answer nm-).

    uv run answer/crag.py smoke      # 5 questions end to end, leaves servers warm
    uv run answer/crag.py tune       # all 75 TUNE questions

Outputs: results/phase12_crag_tune.json (settings, scores, grade quality, firing, cost; no book text; committable),
data/answers/crag_<mode>.json (questions, both answers, searches; git-ignored).
"""

import json
import re
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for p in ("answer", "llm", "retrieval", "ingest", "kg"):
    sys.path.insert(0, str(ROOT / p))

import answer as A  # noqa: E402  (imports pilot first: the harness judge points at Qwen)
import pilot as P  # noqa: E402
import fuse_rerank as F  # noqa: E402
import baseline_retrieval as B  # noqa: E402
from eval_harness import load_golden  # noqa: E402
from eval_harness.metrics import is_refusal, score_run  # noqa: E402
from eval_harness.schema import PipelineOutput, QuestionResult  # noqa: E402
from modal_llm import MODELS  # noqa: E402
from qdrant_client import models  # noqa: E402

GOLDEN = ROOT / "data" / "golden"
SETS = ["golden_mbbs_tune_v1.jsonl", "golden_mbbs_crag_tune_v1.jsonl"]
OUT = ROOT / "data" / "answers"
RESULT = ROOT / "results" / "phase12_crag_tune.json"
COLLECTION = "medical_mbbs_notes_v1"
WORKERS = 32
HARD_STOP = 2.00
PER_SEARCH = 10
MAX_POOL = 23
SMOKE_IDS = ["xb-03", "nm-01", "rw-dh-02", "sim-kh-02", "na-08"]
BOOKS = {"park_psm": "Park's Preventive and Social Medicine (public health, epidemiology, nutrition, programmes)",
         "khurana_ophthal": "Khurana Ophthalmology (eye)", "dhingra_ent": "Dhingra ENT (ear, nose, throat)",
         "bardale_fmt": "Bardale Forensic Medicine and Toxicology (injuries, autopsy, identification, poisons)"}
CATS = {**A.CATS, "rw": "reworded", "nm": "near-miss no-answer"}

GRADED_SYSTEM = F.RERANK_SYSTEM + (
    " Then grade the top 5 passages of your ranking TOGETHER: \"enough\" if they contain the facts for every part of "
    "the question, \"partial\" if they cover only some parts, \"none\" if they do not contain the asked facts at all "
    "(related topics without the asked fact count as none).")

REWRITE_SYSTEM = """You help search four medical textbooks:
""" + "\n".join(f"- {k}: {v}" for k, v in BOOKS.items()) + """
The first search did not find everything the question asks. Write 1 to 3 short search queries (a few medical words
each, one per part of the question, using the textbook terms a book would use). For each, pick the one book that
would cover it, or "any" if unsure."""


def graded_schema(n_pool: int, n: int) -> dict:
    s = F.rerank_schema(n_pool, n)
    s["properties"]["grade"] = {"type": "string", "enum": ["enough", "partial", "none"]}
    s["required"] = ["ranking", "grade"]
    return s


REWRITE_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["searches"],
                  "properties": {"searches": {"type": "array", "minItems": 1, "maxItems": 3, "items": {
                      "type": "object", "additionalProperties": False, "required": ["query", "book"],
                      "properties": {"query": {"type": "string"},
                                     "book": {"type": "string", "enum": ["any", *BOOKS]}}}}}}


def graded_rerank(cl, model: str, question: str, pool: list[dict]) -> dict:
    by = F.chunks_by_id()
    n = min(F.TOP_N, len(pool))
    blocks = "\n\n".join(f"[{i}] {by[h['chunk_id']]['embed_text']}" for i, h in enumerate(pool, start=1))
    t = time.perf_counter()
    r = cl.chat.completions.create(
        model=model, temperature=0, max_tokens=F.MAX_TOKENS, reasoning_effort="low",
        response_format={"type": "json_schema", "json_schema": {"name": "ranking", "schema": graded_schema(len(pool), n)}},
        messages=[{"role": "system", "content": GRADED_SYSTEM.format(n=n)},
                  {"role": "user", "content": f"Question: {question}\n\nPassages:\n\n{blocks}\n\nQuestion: {question}"}])
    raw = r.choices[0].message.content or ""
    try:
        d = json.loads(raw)
        nums, grade, ok = d["ranking"], d["grade"], True
    except Exception:  # unreadable reply: keep RRF order, and treat the grade as partial so CRAG gets a look
        nums, grade, ok = [], "partial", False
    order, seen = [], set()
    for x in nums:
        if isinstance(x, int) and 1 <= x <= len(pool) and x not in seen:
            order.append(x)
            seen.add(x)
    ranked = [pool[i - 1] for i in order] + [h for i, h in enumerate(pool, start=1) if i not in seen]
    return {"ranked": ranked, "order": order, "grade": grade, "json_ok": ok, "s": round(time.perf_counter() - t, 2),
            "tokens_in": r.usage.prompt_tokens, "tokens_out": r.usage.completion_tokens}


def rewrite(cl, model: str, question: str, top: list[dict]) -> dict:
    by = F.chunks_by_id()
    found = "\n".join(f"- {by[h['chunk_id']]['stamp']}" for h in top)
    t = time.perf_counter()
    r = cl.chat.completions.create(
        model=model, temperature=0, max_tokens=800, reasoning_effort="low",
        response_format={"type": "json_schema", "json_schema": {"name": "searches", "schema": REWRITE_SCHEMA}},
        messages=[{"role": "system", "content": REWRITE_SYSTEM},
                  {"role": "user", "content": f"Question: {question}\n\nAlready found (section labels):\n{found}"}])
    try:
        searches = json.loads(r.choices[0].message.content or "")["searches"]
        ok = True
    except Exception:
        searches, ok = [{"query": question, "book": "any"}], False
    return {"searches": searches, "json_ok": ok, "s": round(time.perf_counter() - t, 2),
            "tokens_in": r.usage.prompt_tokens, "tokens_out": r.usage.completion_tokens}


def search_filtered(query: str, book: str, k: int = PER_SEARCH) -> list[dict]:
    """Phase 10 lists (dense, BM25, SPLADE, graph) for one sub-query, limited to one book unless 'any'; RRF."""
    flt = None if book == "any" else models.Filter(must=[models.FieldCondition(
        key="book_id", match=models.MatchValue(value=book))])

    def q(vec, using):
        pts = B._client().query_points(COLLECTION, query=vec, using=using, limit=F.DEPTH, query_filter=flt,
                                       with_payload=B.FIELDS).points
        return [p.payload for p in pts]
    lists = {"dense": q(next(B._dense().query_embed(query)).tolist(), B.DENSE)}
    for name, model in [(B.BM25, B.BM25_MODEL), (B.SPLADE, B.SPLADE_MODEL)]:
        sp = next(B._sparse(model).query_embed(query))
        lists[name] = q(models.SparseVector(indices=sp.indices.tolist(), values=sp.values.tolist()), name)
    g_ids, _ = F.graph_list(query)
    by = F.chunks_by_id()
    lists["graph"] = F.as_hits([c for c in g_ids if book == "any" or by[c]["book_id"] == book])
    return B.rrf(lists)[:k]


def first_pass(items) -> list[dict]:
    """Phase 10 pool for every question (local), then every graded rerank concurrently."""
    B.COLLECTION = COLLECTION
    pools = []
    for it in items:
        t = time.perf_counter()
        lists = F.lists_for(it.question, COLLECTION)
        pools.append((F.rerank_pool(lists), lists["seeds"], (time.perf_counter() - t) * 1000))
    cl, model = P.client("gptoss"), P.E["GPTOSS_MODEL"]
    with ThreadPoolExecutor(WORKERS) as ex:
        rr = list(ex.map(lambda a: graded_rerank(cl, model, a[0].question, a[1][0]), zip(items, pools)))
    return [{"pool": p[0], "seeds": p[1], "search_ms": p[2], **r} for p, r in zip(pools, rr)]


def corrective(items, firsts) -> dict:
    """For questions graded partial|none: rewrite -> filtered searches -> kept top 5 + new -> graded rerank."""
    fire = [i for i, f in enumerate(firsts) if f["grade"] != "enough"]
    if not fire:
        return {}
    cl, model = P.client("gptoss"), P.E["GPTOSS_MODEL"]
    with ThreadPoolExecutor(WORKERS) as ex:
        rws = list(ex.map(lambda i: rewrite(cl, model, items[i].question, firsts[i]["ranked"][:5]), fire))
    pools = []
    for i, rw in zip(fire, rws):
        t = time.perf_counter()
        keep = list(firsts[i]["ranked"][:5])
        have = {h["chunk_id"] for h in keep}
        new = []
        for s in rw["searches"]:
            for h in search_filtered(s["query"], s["book"]):
                if h["chunk_id"] not in have:
                    new.append(h)
                    have.add(h["chunk_id"])
        pools.append((keep + new[:MAX_POOL - len(keep)], (time.perf_counter() - t) * 1000, len(new)))
    with ThreadPoolExecutor(WORKERS) as ex:
        rr = list(ex.map(lambda a: graded_rerank(cl, model, items[a[0]].question, a[1][0]), zip(fire, pools)))
    return {i: {"rewrite": rw, "pool": p[0], "search_ms": p[1], "new_chunks": p[2], **r}
            for i, rw, p, r in zip(fire, rws, pools, rr)}


def to_chunks(ranked: list[dict]) -> list[dict]:
    by = F.chunks_by_id()
    return [{f: by[h["chunk_id"]].get(f) for f in __import__("retrieve").FIELDS} for h in ranked[:5]]


def result_for(it, chunks, answer, lat_ms, tin, tout) -> QuestionResult:
    return QuestionResult(golden_id=it.id, latency_ms=lat_ms, output=PipelineOutput(
        answer=answer, contexts=[A.block(c) for c in chunks], context_ids=[c["book_id"] for c in chunks],
        tokens_in=tin, tokens_out=tout))


def judge(items, results) -> list[float]:
    """Harness score_run (fills results[i].scores) + correctness, concurrent. Returns correctness per question."""
    if not items:
        return []
    score_run(items, results, use_llm_judge=True)
    qcl, qmodel = P.client("qwen"), P.E["QWEN_MODEL"]

    def corr(pair):
        it, res = pair
        if it.question_type == "no_answer":
            return res.scores.get("abstention", 0.0)
        if is_refusal(res.output.answer):
            return 0.0
        return A.grade_one(qcl, qmodel, it.question, it.ground_truth, res.output.answer)
    with ThreadPoolExecutor(WORKERS) as ex:
        return list(ex.map(corr, zip(items, results)))


def load_result() -> dict:
    return json.loads(RESULT.read_text()) if RESULT.exists() else {"phase": 12}


def save(key, value):
    r = load_result()
    r[key] = value
    RESULT.parent.mkdir(exist_ok=True)
    RESULT.write_text(json.dumps(r, indent=2))


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.mean(xs), 4) if xs else None


def run(mode: str):
    items = [it for s in SETS for it in load_golden(str(GOLDEN / s))]
    gmap = json.loads((GOLDEN / "golden_map.json").read_text())
    if mode == "smoke":
        items = [it for it in items if it.id in SMOKE_IDS]
    if "started_at" not in load_result():
        save("started_at", time.time())
    t0 = load_result()["started_at"]
    spent = A.gpu_spent(t0 - 60)
    print(f"0. {len(items)} questions ({mode}); phase GPU so far ${spent['gptoss'] + spent['qwen']:.3f} of ${HARD_STOP}",
          flush=True)
    if spent["gptoss"] + spent["qwen"] + (1.0 if mode == "tune" else 0.3) > HARD_STOP:
        sys.exit("   projected spend would pass the hard stop: not started")

    P.warm("gptoss")
    t = time.perf_counter()
    firsts = first_pass(items)
    w_first = time.perf_counter() - t
    t = time.perf_counter()
    fixes = corrective(items, firsts)
    w_fix = time.perf_counter() - t
    print(f"1. graded reranks {w_first:.0f}s; CRAG fired on {len(fixes)}/{len(items)} "
          f"(grades: {dict((g, sum(f['grade'] == g for f in firsts)) for g in ('enough', 'partial', 'none'))}), "
          f"corrective round {w_fix:.0f}s", flush=True)

    cl, model = P.client("gptoss"), P.E["GPTOSS_MODEL"]
    jobs = [(i, "base", firsts[i]["ranked"]) for i in range(len(items))]
    jobs += [(i, "crag", fx["ranked"]) for i, fx in fixes.items() if fx["grade"] != "none"]
    t = time.perf_counter()
    with ThreadPoolExecutor(WORKERS) as ex:
        outs = list(ex.map(lambda j: A.answer_one(cl, model, items[j[0]].question, to_chunks(j[2])), jobs))
    w_ans = time.perf_counter() - t
    ans = {(j[0], j[1]): o for j, o in zip(jobs, outs)}
    print(f"2. {len(jobs)} answers in {w_ans:.0f}s", flush=True)
    if mode == "tune":
        A.stop("gptoss", t0 - 60)

    base_res, crag_res, crag_idx = [], [], []
    for i, it in enumerate(items):
        f, a = firsts[i], ans[(i, "base")]
        lat = f["search_ms"] + (f["s"] + a["answer_s"]) * 1000
        base_res.append(result_for(it, to_chunks(f["ranked"]), a["answer"], lat,
                                   f["tokens_in"] + a["tokens_in"], f["tokens_out"] + a["tokens_out"]))
        if i in fixes:
            fx = fixes[i]
            extra = fx["rewrite"]["s"] * 1000 + fx["search_ms"] + fx["s"] * 1000
            if fx["grade"] == "none":  # still nothing: decline without generating
                ca, a_s, tin, tout = A.NO_ANSWER, 0.0, 0, 0
            else:
                c2 = ans[(i, "crag")]
                ca, a_s, tin, tout = c2["answer"], c2["answer_s"], c2["tokens_in"], c2["tokens_out"]
            crag_res.append(result_for(it, to_chunks(fx["ranked"]), ca,
                                       f["search_ms"] + f["s"] * 1000 + extra + a_s * 1000,
                                       f["tokens_in"] + fx["rewrite"]["tokens_in"] + fx["tokens_in"] + tin,
                                       f["tokens_out"] + fx["rewrite"]["tokens_out"] + fx["tokens_out"] + tout))
            crag_idx.append(i)

    P.warm("qwen")
    t = time.perf_counter()
    base_corr = judge(items, base_res)
    crag_corr = judge([items[i] for i in crag_idx], crag_res)
    w_judge = time.perf_counter() - t
    print(f"3. judged {len(base_res)} baseline + {len(crag_res)} CRAG answers in {w_judge:.0f}s", flush=True)
    if mode == "tune":
        A.stop("qwen", t0 - 60)
        time.sleep(5)

    # rows: baseline and CRAG side by side (CRAG = baseline where it did not fire)
    cpos = {i: k for k, i in enumerate(crag_idx)}
    rows = []
    for i, it in enumerate(items):
        b = base_res[i]
        c = crag_res[cpos[i]] if i in cpos else b
        cat = it.id.split("-")[0]
        need = {p["book_id"] for p in gmap.get(it.id, {}).get("parts", [])}
        rows.append({"id": it.id, "category": cat, "set": "crag_tune" if cat in ("rw", "nm") else "tune",
                     "answerable": it.question_type != "no_answer", "grade1": firsts[i]["grade"],
                     "grade2": fixes[i]["grade"] if i in fixes else None, "fired": i in fixes,
                     "evidence_recall5_first": b.scores.get("evidence_recall"),
                     "evidence_recall5_crag": c.scores.get("evidence_recall"),
                     "xb_both5_first": float(need <= set(b.output.context_ids)) if cat == "xb" else None,
                     "correct_base": base_corr[i], "correct_crag": crag_corr[cpos[i]] if i in cpos else base_corr[i],
                     "faith_base": b.scores.get("faithfulness"), "faith_crag": c.scores.get("faithfulness"),
                     "refused_base": is_refusal(b.output.answer), "refused_crag": is_refusal(c.output.answer),
                     "latency_base_s": round(b.latency_ms / 1000, 2), "latency_crag_s": round(c.latency_ms / 1000, 2),
                     "searches": fixes[i]["rewrite"]["searches"] if i in fixes else None,
                     "new_chunks": fixes[i]["new_chunks"] if i in fixes else None})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"crag_{mode}.json").write_text(json.dumps(
        [{"id": it.id, "question": it.question, "reference": it.ground_truth,
          "answer_base": base_res[i].output.answer,
          "answer_crag": (crag_res[cpos[i]].output.answer if i in cpos else None),
          "top5_first": [h["chunk_id"] for h in firsts[i]["ranked"][:5]],
          "top5_crag": [h["chunk_id"] for h in fixes[i]["ranked"][:5]] if i in fixes else None, **rows[i]}
         for i, it in enumerate(items)], indent=1, ensure_ascii=False))

    def side(rs, key):
        return mean([r[key] for r in rs])

    def block(rs):
        return {"n": len(rs), "correct_base": side(rs, "correct_base"), "correct_crag": side(rs, "correct_crag"),
                "fired": sum(r["fired"] for r in rs)}
    ans_rows = [r for r in rows if r["answerable"]]
    na_rows = [r for r in rows if not r["answerable"]]
    t60 = [r for r in rows if r["set"] == "tune"]
    out = {
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "n_questions": len(items),
        "settings": {"collection": COLLECTION, "grader": "inside the gpt-oss-20b rerank call (grade of its top 5)",
                     "rewrite": "gpt-oss-20b, 1-3 searches with book filter", "per_search": PER_SEARCH,
                     "max_pool": MAX_POOL, "kept": "first top 5 always kept", "rounds": 1,
                     "still_none": "no-answer line, no generation", "answer_model": MODELS["gptoss"]["repo"],
                     "judge": MODELS["qwen"]["repo"], "workers": WORKERS},
        "overall": {"all": block(rows), "tune_60": block(t60), "crag_tune_15": block([r for r in rows if r["set"] == "crag_tune"]),
                    "answerable": block(ans_rows), "no_answer": block(na_rows)},
        "abstention": {"base": side(na_rows, "correct_base"), "crag": side(na_rows, "correct_crag")},
        "false_refusal": {"base": mean([float(r["refused_base"]) for r in ans_rows]),
                          "crag": mean([float(r["refused_crag"]) for r in ans_rows])},
        "faithfulness": {"base": side(ans_rows, "faith_base"), "crag": side(ans_rows, "faith_crag")},
        "by_category": {CATS[c]: block([r for r in rows if r["category"] == c]) for c in CATS
                        if any(r["category"] == c for r in rows)},
        "changed": {"fixed": [r["id"] for r in rows if r["correct_crag"] > r["correct_base"]],
                    "broken": [r["id"] for r in rows if r["correct_crag"] < r["correct_base"]]},
        "grade_quality": {
            "answerable_evidence_in_top5": {g: {"n": sum(1 for r in ans_rows if r["grade1"] == g and r["evidence_recall5_first"] == 1),
                                                "of": sum(1 for r in ans_rows if r["grade1"] == g)} for g in ("enough", "partial", "none")},
            "no_answer_grades": {g: sum(1 for r in na_rows if r["grade1"] == g) for g in ("enough", "partial", "none")}},
        "graded_rerank_retrieval_53": {"recall@5": mean([r["evidence_recall5_first"] for r in t60 if r["answerable"]]),
                                       "xb_both@5": mean([r["xb_both5_first"] for r in t60 if r["xb_both5_first"] is not None]),
                                       "phase10_test_b": {"recall@5": 0.981, "xb_both@5": 1.0}},
        "json_ok": {"rerank_first": sum(f["json_ok"] for f in firsts),
                    "rewrite": sum(fx["rewrite"]["json_ok"] for fx in fixes.values()),
                    "rerank_second": sum(fx["json_ok"] for fx in fixes.values())},
        "latency_s": {"base_p50": statistics.median(r["latency_base_s"] for r in rows),
                      "crag_p50": statistics.median(r["latency_crag_s"] for r in rows),
                      "crag_fired_p50": statistics.median([r["latency_crag_s"] for r in rows if r["fired"]] or [0]),
                      "note": f"measured with up to {min(WORKERS, len(items))} questions in flight"},
        "walls_s": {"first": round(w_first), "corrective": round(w_fix), "answers": round(w_ans), "judge": round(w_judge)},
        "gpu_usd_phase_so_far": {k: v for k, v in A.gpu_spent(t0 - 60).items() if k != "containers"},
        "containers": A.gpu_spent(t0 - 60)["containers"], "per_question": rows,
    }
    out["gpu_usd_phase_so_far"]["total"] = round(out["gpu_usd_phase_so_far"]["gptoss"] + out["gpu_usd_phase_so_far"]["qwen"], 4)
    save(mode, out)
    print(json.dumps({k: out[k] for k in ("overall", "abstention", "false_refusal", "faithfulness", "changed",
                                          "grade_quality", "graded_rerank_retrieval_53", "json_ok", "latency_s",
                                          "walls_s", "gpu_usd_phase_so_far")}, indent=1))


if __name__ == "__main__":
    run(sys.argv[1])
