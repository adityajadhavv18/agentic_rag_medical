"""Phase 12b: CRAG triggered by the answer model's "I don't know" (his choice 2026-12-04), instead of a grade.

Phase 12 showed the grade inside the reranker was a poor trigger: it called 27 answerable questions "partial" though
all had their evidence in the top 5 (one right answer broke), and it called the real miss xb-03 "enough". So here the
answer model decides: it reads the top 5 and either answers or says "I don't know".

    question -> Phase 10 pool -> rerank -> top 5 -> answer
      answered        -> done (right answers are never touched)
      "I don't know"  -> ONE corrective round (the Phase 12 code, unchanged):
           rewrite into 1-3 searches with a book (sees the question + stamps of the top 5, never text)
           -> filtered dense + BM25 + SPLADE + graph per search, RRF, top 10 new chunks
           -> first top 5 KEPT + new chunks (max 23) -> rerank -> new top 5 -> answer again
         The answer model decides again: it may still say "I don't know" (wanted for no-answer questions).

Paired, and no unasked re-runs: the 75 Phase 12 questions reuse their saved Phase 12 baseline (first top 5, answer,
judged scores; data/answers/crag_tune.json + results/phase12_crag_tune.json). Only their "I don't know" answers get
the corrective round and are judged. The 6 new hard cross-book questions (xb-h01..06, golden_mbbs_crag_tune_v1) get
the same baseline here (graded rerank call, grade ignored), then the same trigger.

    uv run answer/crag_idk.py smoke    # xb-03 + xb-h04 end to end, leaves servers warm
    uv run answer/crag_idk.py tune     # all 81 TUNE questions (60 + 15 + 6)

Outputs: results/phase12b_idk_trigger.json (scores, firing, fixed/broken, cost; no book text; committable),
data/answers/crag_idk_<mode>.json (questions, answers, searches; git-ignored).
"""

import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "answer"))

import crag as C  # noqa: E402  (sets the other paths, imports answer/pilot first)
import answer as A  # noqa: E402
import pilot as P  # noqa: E402
import fuse_rerank as F  # noqa: E402
from eval_harness import load_golden  # noqa: E402
from eval_harness.metrics import is_refusal  # noqa: E402
from modal_llm import MODELS  # noqa: E402

RESULT = ROOT / "results" / "phase12b_idk_trigger.json"
SAVED_ANS = ROOT / "data" / "answers" / "crag_tune.json"
SAVED_RES = ROOT / "results" / "phase12_crag_tune.json"
HARD_STOP = 1.00
SMOKE_IDS = ["xb-03", "xb-h04"]


def load_result() -> dict:
    return json.loads(RESULT.read_text()) if RESULT.exists() else {"phase": "12b"}


def save(key, value):
    r = load_result()
    r[key] = value
    RESULT.parent.mkdir(exist_ok=True)
    RESULT.write_text(json.dumps(r, indent=2))


def corrective(questions: list[str], tops: list[list[dict]]) -> list[dict]:
    """Phase 12 corrective round for each (question, kept top 5): rewrite -> filtered searches -> rerank."""
    cl, model = P.client("gptoss"), P.E["GPTOSS_MODEL"]
    with ThreadPoolExecutor(C.WORKERS) as ex:
        rws = list(ex.map(lambda a: C.rewrite(cl, model, a[0], a[1]), zip(questions, tops)))
    pools = []
    for rw, keep in zip(rws, tops):
        t = time.perf_counter()
        have, new = {h["chunk_id"] for h in keep}, []
        for s in rw["searches"]:
            for h in C.search_filtered(s["query"], s["book"]):
                if h["chunk_id"] not in have:
                    new.append(h)
                    have.add(h["chunk_id"])
        pools.append((list(keep) + new[:C.MAX_POOL - len(keep)], (time.perf_counter() - t) * 1000, len(new)))
    with ThreadPoolExecutor(C.WORKERS) as ex:
        rr = list(ex.map(lambda a: C.graded_rerank(cl, model, a[0], a[1][0]), zip(questions, pools)))
    return [{"rewrite": rw, "pool": p[0], "search_ms": p[1], "new_chunks": p[2], **r} for rw, p, r in zip(rws, pools, rr)]


def run(mode: str):
    items = [it for s in C.SETS for it in load_golden(str(C.GOLDEN / s))]
    gmap = json.loads((C.GOLDEN / "golden_map.json").read_text())
    if mode == "smoke":
        items = [it for it in items if it.id in SMOKE_IDS]
    saved_ans = {r["id"]: r for r in json.loads(SAVED_ANS.read_text())}
    saved_row = {r["id"]: r for r in json.loads(SAVED_RES.read_text())["tune"]["per_question"]}
    if "started_at" not in load_result():
        save("started_at", time.time())
    t0 = load_result()["started_at"]
    spent = A.gpu_spent(t0 - 60)
    print(f"0. {len(items)} questions ({mode}); phase 12b GPU so far ${spent['gptoss'] + spent['qwen']:.3f} "
          f"of ${HARD_STOP}", flush=True)
    if spent["gptoss"] + spent["qwen"] + (0.5 if mode == "tune" else 0.25) > HARD_STOP:
        sys.exit("   projected spend would pass the hard stop: not started")

    # baseline: saved Phase 12 for the 75, fresh (same code) for questions without a saved run
    new = [it for it in items if it.id not in saved_ans]
    cl, model = P.client("gptoss"), P.E["GPTOSS_MODEL"]
    P.warm("gptoss")
    t = time.perf_counter()
    base = {}
    if new:
        firsts = C.first_pass(new)
        with ThreadPoolExecutor(C.WORKERS) as ex:
            outs = list(ex.map(lambda a: A.answer_one(cl, model, a[0].question, C.to_chunks(a[1]["ranked"])),
                               zip(new, firsts)))
        for it, f, a in zip(new, firsts, outs):
            base[it.id] = {"from": "this run", "top5": f["ranked"][:5], "answer": a["answer"],
                           "latency_ms": f["search_ms"] + (f["s"] + a["answer_s"]) * 1000,
                           "tin": f["tokens_in"] + a["tokens_in"], "tout": f["tokens_out"] + a["tokens_out"]}
    for it in items:
        if it.id in saved_ans:
            s = saved_ans[it.id]
            base[it.id] = {"from": "phase 12 saved", "top5": F.as_hits(s["top5_first"]), "answer": s["answer_base"],
                           "latency_ms": saved_row[it.id]["latency_base_s"] * 1000}
    w_base = time.perf_counter() - t

    fire = [it for it in items if is_refusal(base[it.id]["answer"])]
    t = time.perf_counter()
    fixes = dict(zip([it.id for it in fire], corrective([it.question for it in fire],
                                                         [base[it.id]["top5"] for it in fire]))) if fire else {}
    with ThreadPoolExecutor(C.WORKERS) as ex:
        couts = list(ex.map(lambda it: A.answer_one(cl, model, it.question, C.to_chunks(fixes[it.id]["ranked"])),
                            fire))
    w_fix = time.perf_counter() - t
    print(f"1. baseline {len(new)} new + {len(items) - len(new)} saved ({w_base:.0f}s); "
          f"'I don't know' -> corrective round on {len(fire)}/{len(items)} ({w_fix:.0f}s)", flush=True)
    if mode == "tune":
        A.stop("gptoss", t0 - 60)

    # judge: the new baselines + every corrective answer (Qwen3-32B, exactly as Phase 11/12)
    new_res = [C.result_for(it, C.to_chunks(base[it.id]["top5"]), base[it.id]["answer"], base[it.id]["latency_ms"],
                            base[it.id]["tin"], base[it.id]["tout"]) for it in new]
    crag_res = []
    for it, a in zip(fire, couts):
        fx, b = fixes[it.id], base[it.id]
        extra = (fx["rewrite"]["s"] + fx["s"] + a["answer_s"]) * 1000 + fx["search_ms"]
        crag_res.append(C.result_for(it, C.to_chunks(fx["ranked"]), a["answer"], b["latency_ms"] + extra,
                                     fx["rewrite"]["tokens_in"] + fx["tokens_in"] + a["tokens_in"],
                                     fx["rewrite"]["tokens_out"] + fx["tokens_out"] + a["tokens_out"]))
    P.warm("qwen")
    t = time.perf_counter()
    new_corr = C.judge(new, new_res)
    crag_corr = C.judge(fire, crag_res)
    w_judge = time.perf_counter() - t
    print(f"2. judged {len(new_res)} new baseline + {len(crag_res)} corrective answers in {w_judge:.0f}s", flush=True)
    if mode == "tune":
        A.stop("qwen", t0 - 60)
        time.sleep(5)

    npos = {it.id: k for k, it in enumerate(new)}
    fpos = {it.id: k for k, it in enumerate(fire)}
    rows = []
    for it in items:
        cat = it.id.split("-")[0]
        if it.id in npos:
            r = new_res[npos[it.id]]
            b = {"correct": new_corr[npos[it.id]], "faith": r.scores.get("faithfulness"),
                 "ev": r.scores.get("evidence_recall")}
        else:
            s = saved_row[it.id]
            b = {"correct": s["correct_base"], "faith": s["faith_base"], "ev": s["evidence_recall5_first"]}
        c = b
        if it.id in fpos:
            r = crag_res[fpos[it.id]]
            c = {"correct": crag_corr[fpos[it.id]], "faith": r.scores.get("faithfulness"),
                 "ev": r.scores.get("evidence_recall")}
        parts = gmap.get(it.id, {}).get("parts", [])

        def parts_in(top):
            ids = {h["chunk_id"] for h in top[:5]}
            return sum(any(x in ids for x in p["chunk_ids"]) for p in parts)
        rows.append({
            "id": it.id, "category": "xb-hard" if it.id.startswith("xb-h") else cat,
            "set": "crag_tune" if cat in ("rw", "nm") or it.id.startswith("xb-h") else "tune",
            "answerable": it.question_type != "no_answer", "baseline_from": base[it.id]["from"],
            "fired": it.id in fixes, "correct_base": b["correct"], "correct_crag": c["correct"],
            "refused_base": is_refusal(base[it.id]["answer"]),
            "refused_crag": is_refusal(crag_res[fpos[it.id]].output.answer) if it.id in fpos
            else is_refusal(base[it.id]["answer"]),
            "evidence_recall5_base": b["ev"], "evidence_recall5_crag": c["ev"],
            "parts": len(parts), "parts_in_top5_base": parts_in(base[it.id]["top5"]),
            "parts_in_top5_crag": parts_in(fixes[it.id]["ranked"]) if it.id in fixes
            else parts_in(base[it.id]["top5"]),
            "faith_base": b["faith"], "faith_crag": c["faith"],
            "latency_base_s": round(base[it.id]["latency_ms"] / 1000, 2),
            "latency_crag_s": round(crag_res[fpos[it.id]].latency_ms / 1000, 2) if it.id in fpos
            else round(base[it.id]["latency_ms"] / 1000, 2),
            "searches": fixes[it.id]["rewrite"]["searches"] if it.id in fixes else None,
            "new_chunks": fixes[it.id]["new_chunks"] if it.id in fixes else None})
    C.OUT.mkdir(parents=True, exist_ok=True)
    (C.OUT / f"crag_idk_{mode}.json").write_text(json.dumps(
        [{"id": it.id, "question": it.question, "reference": it.ground_truth, "answer_base": base[it.id]["answer"],
          "answer_crag": crag_res[fpos[it.id]].output.answer if it.id in fpos else None,
          "top5_base": [h["chunk_id"] for h in base[it.id]["top5"]],
          "top5_crag": [h["chunk_id"] for h in fixes[it.id]["ranked"][:5]] if it.id in fixes else None, **row}
         for it, row in zip(items, rows)], indent=1, ensure_ascii=False))

    def block(rs):
        return {"n": len(rs), "correct_base": C.mean([r["correct_base"] for r in rs]),
                "correct_crag": C.mean([r["correct_crag"] for r in rs]), "fired": sum(r["fired"] for r in rs)}
    ans_rows = [r for r in rows if r["answerable"]]
    na_rows = [r for r in rows if not r["answerable"]]
    cats = {**C.CATS, "xb-hard": "hard cross-book"}
    spent = A.gpu_spent(t0 - 60)
    out = {
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "n_questions": len(items),
        "settings": {"trigger": "answer model replies 'I don't know' (harness is_refusal)",
                     "corrective_round": "Phase 12 code: rewrite 1-3 searches with book filter, top 10 new each, "
                                         "first top 5 kept, max pool 23, rerank, answer again", "rounds": 1,
                     "baseline": "Phase 12 saved run for the 75; same code fresh for xb-h01..06",
                     "answer_model": MODELS["gptoss"]["repo"], "judge": MODELS["qwen"]["repo"]},
        "overall": {"all": block(rows), "tune_60": block([r for r in rows if r["set"] == "tune"]),
                    "crag_tune_21": block([r for r in rows if r["set"] == "crag_tune"]),
                    "answerable": block(ans_rows), "no_answer": block(na_rows),
                    "cross_book_all_12": block([r for r in rows if r["category"] in ("xb", "xb-hard")])},
        "abstention": {"base": C.mean([r["correct_base"] for r in na_rows]),
                       "crag": C.mean([r["correct_crag"] for r in na_rows])},
        "false_refusal": {"base": C.mean([float(r["refused_base"]) for r in ans_rows]),
                          "crag": C.mean([float(r["refused_crag"]) for r in ans_rows])},
        "by_category": {cats[k]: block([r for r in rows if r["category"] == k]) for k in cats
                        if any(r["category"] == k for r in rows)},
        "changed": {"fixed": [r["id"] for r in rows if r["correct_crag"] > r["correct_base"]],
                    "broken": [r["id"] for r in rows if r["correct_crag"] < r["correct_base"]]},
        "fired_on": [r["id"] for r in rows if r["fired"]],
        "evidence_after_round": {r["id"]: f"{r['parts_in_top5_base']}->{r['parts_in_top5_crag']} of {r['parts']}"
                                 for r in rows if r["fired"] and r["answerable"]},
        "json_ok": {"rewrite": sum(f["rewrite"]["json_ok"] for f in fixes.values()),
                    "rerank": sum(f["json_ok"] for f in fixes.values()), "of": len(fixes)},
        "latency_s": {"base_p50": statistics.median(r["latency_base_s"] for r in rows),
                      "crag_p50": statistics.median(r["latency_crag_s"] for r in rows),
                      "crag_fired_p50": statistics.median([r["latency_crag_s"] for r in rows if r["fired"]] or [0]),
                      "note": "saved Phase 12 latencies (32 in flight) + this run's corrective round"},
        "walls_s": {"baseline": round(w_base), "corrective": round(w_fix), "judge": round(w_judge)},
        "gpu_usd_phase12b_so_far": {"gptoss": spent["gptoss"], "qwen": spent["qwen"],
                                    "total": round(spent["gptoss"] + spent["qwen"], 4)},
        "containers": spent["containers"], "per_question": rows,
    }
    save(mode, out)
    print(json.dumps({k: out[k] for k in ("overall", "abstention", "false_refusal", "changed", "fired_on",
                                          "evidence_after_round", "json_ok", "latency_s", "walls_s",
                                          "gpu_usd_phase12b_so_far")}, indent=1))


if __name__ == "__main__":
    run(sys.argv[1])
