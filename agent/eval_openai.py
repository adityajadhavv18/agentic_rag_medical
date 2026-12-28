"""The live agent on OpenAI (ANSWER_PROVIDER=openai) against the saved gpt-oss-20b results. TUNE only, never the test split.

    uv run agent/eval_openai.py

All 131 TUNE items go through the whole agent again, because every LLM step now runs on another model:
  - 81 earlier questions  compared per question with results/phase12b_idk_trigger.json (correct_crag)
  - 40 intent questions   router accuracy, fixed replies, vague ones answered after clarifying
  - 10 two-turn conversations
Judge and simulated student: Qwen3-32B on Modal, same GRADE prompt as before. It boots in the background while the
questions that don't need it run, and is always stopped at the end.
Text goes to data/agent/openai_eval_runs.json (git-ignored); scores to results/openai_agent_tune.json (committable).
"""

import json
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import eval_agent as E
from eval_agent import A, G, P, T, mean

OUT = E.ROOT / "results" / "openai_agent_tune.json"
RUNS = E.ROOT / "data" / "agent" / "openai_eval_runs.json"
USD_IN, USD_OUT = 0.15, 0.60  # gpt-4o-mini list price per 1M tokens


def main():
    if P.answer_provider() != "openai":
        sys.exit("set ANSWER_PROVIDER=openai in .env first")
    t0 = time.time()
    tr = E.new_trace("openai_tune")
    G.set_trace(tr)
    old = E.old_items()
    by = {it.id: it for it in old}
    news = E.intent_items()
    convs = [json.loads(x) for x in E.MEMORY_SET.read_text().splitlines() if x.strip()]
    graph = G.build()
    T.notes()
    ready, boot_error = threading.Event(), []

    def boot():
        try:
            P.warm("qwen")
        except Exception as e:
            boot_error.append(e)
        ready.set()

    def need_qwen():
        ready.wait()
        if boot_error:
            raise boot_error[0]

    def single(qid, q, hidden=None, thread=None):
        if hidden:
            need_qwen()  # the simulated student may be asked
        try:
            return E.run_one(graph, tr, qid, q, hidden, thread)
        except Exception as e:
            print(f"   ERROR {qid}: {type(e).__name__} {str(e)[:200]}", flush=True)
            return {"state": {}, "asks": [], "wall_s": None, "error": str(e)[:300]}

    def converse(c):
        th = f"{tr.run_id}:{c['id']}"
        t1 = single(f"{c['id']}/t1", c["turn1"], None, th)
        return t1, single(f"{c['id']}/t2", c["turn2"], by[c["hidden_id"]].question, th)

    def grade(it, ans):
        need_qwen()
        return A.grade_one(P.client("qwen"), P.E["QWEN_MODEL"], it.question, it.ground_truth, ans)

    def score(it, r):
        ans = r["state"].get("answer")
        declined = not ans or T.is_idk(ans)
        if "error" in r:
            return 0.0
        if it.question_type == "no_answer":
            return float(declined)
        return 0.0 if declined else grade(it, ans)

    threading.Thread(target=boot, daemon=True).start()
    try:
        with ThreadPoolExecutor(E.WORKERS) as ex:
            f_old = [ex.submit(single, it.id, it.question) for it in old]
            f_new = [ex.submit(single, d["id"], d["question"]) for d in news if not d.get("hidden_id")]
            r_old = [f.result() for f in f_old]
            r_new = dict(zip([d["id"] for d in news if not d.get("hidden_id")], [f.result() for f in f_new]))
            print(f"1. {len(old) + len(r_new)} single questions done, {time.time() - t0:.0f}s", flush=True)
            hid = [d for d in news if d.get("hidden_id")]
            f_hid = [ex.submit(single, d["id"], d["question"], by[d["hidden_id"]].question) for d in hid]
            f_conv = [ex.submit(converse, c) for c in convs]
            r_new |= {d["id"]: f.result() for d, f in zip(hid, f_hid)}
            r_conv = [f.result() for f in f_conv]
            print(f"2. vague + conversations done, {time.time() - t0:.0f}s", flush=True)
            s_old = list(ex.map(score, old, r_old))
            s_vague = dict(zip([d["id"] for d in hid],
                               ex.map(lambda d: score(by[d["hidden_id"]], r_new[d["id"]]), hid)))
            s_conv = list(ex.map(lambda a: score(by[a[0]["hidden_id"]], a[1][1]), zip(convs, r_conv)))
            print(f"3. judged, {time.time() - t0:.0f}s", flush=True)
    finally:
        A.stop("qwen", t0 - 60)
    time.sleep(5)
    gpu = A.gpu_spent(t0 - 60)["qwen"]

    saved = {r["id"]: r for r in json.loads(E.SAVED_12B.read_text())["tune"]["per_question"]}
    rows, runs = [], {}
    for it, r, c in zip(old, r_old, s_old):
        st = r["state"]
        ans = st.get("answer")
        rows.append({"id": it.id, "answerable": it.question_type != "no_answer", "route": st.get("route", []),
                     "declined": not ans or T.is_idk(ans), "correct": c, "correct_gptoss": saved[it.id]["correct_crag"],
                     "cited": len(st.get("citations") or []), "wall_s": r["wall_s"], "error": r.get("error")})
        runs[it.id] = {"question": it.question, "reference": it.ground_truth, "answer": ans, "correct": c}
    n_rows = []
    for d in news:
        r = r_new[d["id"]]
        st = r["state"]
        first = next((s["intent"] for s in st.get("steps", []) if s["node"] == "router"), None)
        n_rows.append({"id": d["id"], "expected": d["intent"], "intent": first, "route": st.get("route", []),
                       "ok": E.accepted(d["intent"], first, d["id"]), "asked": len(r["asks"]),
                       "declined": not st.get("answer") or T.is_idk(st["answer"]), "correct": s_vague.get(d["id"])})
        runs[d["id"]] = {"question": d["question"], "answer": st.get("answer") or st.get("reply")}
    c_rows = []
    for c, (_, t2), k in zip(convs, r_conv, s_conv):
        rw = next((s for s in t2["state"].get("steps", []) if s["node"] == "rewrite"), {})
        c_rows.append({"id": c["id"], "kind": c["kind"], "depends_ok": bool(rw.get("depends")) == (c["kind"] == "follow_up"),
                       "correct": k})
        runs[c["id"]] = {"turn2": c["turn2"], "rewritten": t2["state"].get("standalone"), "answer": t2["state"].get("answer")}

    ev = tr.events()
    tin, tout = (sum(e.get(k) or 0 for e in ev) for k in ("tokens_in", "tokens_out"))
    ansr = [r for r in rows if r["answerable"]]
    ooo = [r for r in n_rows if r["expected"] == "out_of_scope"]

    def side(k):
        return {"all_81": mean([r[k] for r in rows]), "answerable": mean([r[k] for r in ansr]),
                "no_answer": mean([r[k] for r in rows if not r["answerable"]])}
    summ = {"openai": side("correct"), "gptoss": side("correct_gptoss"),
            "false_refusals": [r["id"] for r in ansr if r["declined"]],
            "worse": {r["id"]: [r["correct_gptoss"], r["correct"]] for r in rows if r["correct"] < r["correct_gptoss"]},
            "better": {r["id"]: [r["correct_gptoss"], r["correct"]] for r in rows if r["correct"] > r["correct_gptoss"]},
            "answers_without_citation": [r["id"] for r in rows if not r["declined"] and not r["cited"]],
            "not_sent_to_search": [r["id"] for r in rows if "retrieve" not in r["route"]],
            "crag_fired": sum("crag" in r["route"] for r in rows),
            "intent_acc_40": mean([float(r["ok"]) for r in n_rows]),
            "intent_confusion": {f"{a}->{b}": n for (a, b), n in
                                 sorted(Counter((r["expected"], str(r["intent"])) for r in n_rows).items())},
            "out_of_scope_declined": f"{sum(r['declined'] for r in ooo)}/{len(ooo)}",
            "vague_correct": mean([r["correct"] for r in n_rows]),
            "memory_depends_ok": f"{sum(r['depends_ok'] for r in c_rows)}/{len(c_rows)}",
            "memory_correct": mean([r["correct"] for r in c_rows]),
            "median_s": E.statistics.median([r["wall_s"] for r in rows if r["wall_s"]]),
            "errors": [r["id"] for r in rows if r["error"]]}
    cost = {"openai_usd_logged_tokens": round((tin * USD_IN + tout * USD_OUT) / 1e6, 4), "tokens_in": tin,
            "tokens_out": tout, "qwen_judge_gpu_usd": gpu}
    RUNS.write_text(json.dumps(runs, indent=1, ensure_ascii=False))
    OUT.write_text(json.dumps({"run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "run_id": tr.run_id,
                               "model": P.OPENAI_MODEL, "router_fewshot": G.ROUTER_FEWSHOT,
                               "judge": "Qwen3-32B, Phase 11 GRADE prompt", "summary": summ, "cost": cost,
                               "wall_s": round(time.time() - t0), "rows_81": rows, "rows_40": n_rows,
                               "rows_memory": c_rows}, indent=2))
    print(json.dumps(summ, indent=1), "\n", cost, f"\nwall {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
