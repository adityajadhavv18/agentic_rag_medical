"""Phase 13: TUNE evaluation of the LangGraph agent (agent/graph.py). The test split is never run.

    uv run agent/eval_agent.py router_ab   # router alone, with vs without few-shots, on 81 + 40 questions
    uv run agent/eval_agent.py smoke       # 5 messages end to end (one per path), leaves both GPUs warm
    uv run agent/eval_agent.py tune        # the 40 intent questions end to end + the 81 scored, stops the GPUs
    uv run agent/eval_agent.py tune_vague  # only the 12 vague ones (the only ones that reach merge), after the merge fix
    uv run agent/eval_agent.py memory      # 10 two-turn conversations (7 follow-ups, 3 topic switches)
    uv run agent/eval_agent.py test        # THE TEST SPLIT (40), once, only on his explicit say-so (2026-12-13)

Questions
  - the 81 earlier TUNE questions (golden_mbbs_tune_v1 60 + golden_mbbs_crag_tune_v1 21): every one is a real
    question on the books' topics (incl. the 14 no-answer ones, which the books step must decline), so the router
    must send all 81 to search. A different intent is a FALSE BLOCK.
  - golden_mbbs_intent_tune_v1 (40, git-ignored): 12 vague (each points to a TUNE question = what the student really
    meant, so its checked reference answer is reused), 12 out of scope (6 not medical, 6 medical outside the books:
    key terms checked absent from all chunks), 8 chat, 8 in scope but casually worded.

router_ab (rule fixed before the run): the router with few-shots wins if it has FEWER false blocks on the 81; if
equal, HIGHER intent accuracy on the 40; if still equal, no few-shots (simpler). His decision (2026-12-13): an
out-of-scope message the router calls vague is ACCEPTED (it gets clarifying questions, then is refused), so the
accuracy used by the rule counts out_of_scope->vague as correct; the strict accuracy is reported too. The 81's router intents of the
winner are then reused by `tune` (no re-run): the pipeline after the router is unchanged, so a question the router
sends to search keeps its saved Phase 12b score (results/phase12b_idk_trigger.json, correct_crag); a blocked
answerable question scores 0.

tune: the 40 run through the whole graph, concurrently. For a vague message the graph pauses with its clarifying
questions; Qwen3-32B plays the student (EVAL SIDE ONLY, never inside the agent): it knows the real question and picks
the matching options (or a short "Other"). The final answer is judged against the real question's reference with the
Phase 11 GRADE prompt (Qwen3-32B, the fixed judge). Chat and out-of-scope replies are checked by code (fixed texts):
an out-of-scope message is correct if it ends in a refusal, directly or after clarifying questions (his decision);
a medical question outside the books (om-*) is also correct if search ends in "I don't know" (router v3).

memory (conversation memory, 2026-12-13): golden_mbbs_memory_tune_v1 (10, git-ignored, written once before any run).
Each conversation is one thread: turn 1 sets a topic, turn 2 is either a follow-up that only makes sense with turn 1
(7, "mf-") or a complete question on another topic (3, "ms-", the TUNE question word for word). Turn 2 points to a
TUNE question (hidden_id), so its checked reference is reused: the turn-2 answer is judged like the vague set.
Checked: follow-ups -> rewrite says depends_on_history; switches -> it says no and the question stays unchanged.
The 81 single questions need no re-run: a first message has no history, so the rewrite step makes no call.

test (his explicit go, 2026-12-13, after the agent logic was frozen): golden_mbbs_test_v1 (40: 35 answerable, 5
no-answer) through the whole agent, one fresh conversation each. Scored like Phase 11: a no-answer question is
correct if the agent declines (router refusal or "I don't know"); an answerable one that is declined or blocked
scores 0; otherwise Qwen3-32B grades it with the GRADE prompt. If the router asks back, Qwen3-32B plays the student
with the question itself as the real question. No RAGAS metrics (correctness only).

Every agent step is logged: data/agent/traces/<mode>.jsonl (+ <mode>.md readable), git-ignored.
Results: results/phase13_agent_tune.json (ids, intents, scores, cost; no text; committable).
"""

import json
import statistics
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "agent"))

import tools as T  # noqa: E402  (sets the paths; imports answer/pilot)
import graph as G  # noqa: E402
import prompts as PR  # noqa: E402
import answer as A  # noqa: E402
import pilot as P  # noqa: E402
from eval_harness import load_golden  # noqa: E402
from langgraph.types import Command  # noqa: E402
from modal_llm import MODELS  # noqa: E402
from tracelog import Trace  # noqa: E402

GOLDEN = ROOT / "data" / "golden"
OLD_SETS = ["golden_mbbs_tune_v1.jsonl", "golden_mbbs_crag_tune_v1.jsonl"]
INTENT_SET = GOLDEN / "golden_mbbs_intent_tune_v1.jsonl"
SAVED_12B = ROOT / "results" / "phase12b_idk_trigger.json"
RESULT = ROOT / "results" / "phase13_agent_tune.json"
TRACES = ROOT / "data" / "agent" / "traces"
WORKERS = 32
HARD_STOP = 2.00
ESTIMATE = {"router_ab": 0.10, "smoke": 0.30, "tune": 0.60, "tune_vague": 0.25, "memory": 0.30, "test": 0.35}
TEST_SET = GOLDEN / "golden_mbbs_test_v1.jsonl"
MEMORY_SET = GOLDEN / "golden_mbbs_memory_tune_v1.jsonl"
SMOKE_IDS = ["ch-01", "oo-01", "va-01", "ic-01"]
SMOKE_OLD = ["na-08"]

SIM_USER = """You are an MBBS student using a study assistant. Your real question is: "{hidden}"
You first typed only: "{message}". The assistant asked the clarifying questions below. For each question, pick every
option that matches your real question (several if several match). Use "other" only if no option fits, with at most
6 words naming what you mean; otherwise leave "other" empty. Do not paste your real question.

{questions}"""

SIM_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["answers"],
              "properties": {"answers": {"type": "array", "items": {
                  "type": "object", "additionalProperties": False, "required": ["question_number", "selected", "other"],
                  "properties": {"question_number": {"type": "integer"},
                                 "selected": {"type": "array", "items": {"type": "string"}},
                                 "other": {"type": "string"}}}}}}


# ---------- helpers ----------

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


def intent_items() -> list[dict]:
    return [json.loads(line) for line in INTENT_SET.read_text().splitlines() if line.strip()]


def old_items():
    return [it for s in OLD_SETS for it in load_golden(str(GOLDEN / s))]


def accepted(expected: str, got: str, qid: str = "") -> bool:
    """His decision: out of scope sent to clarification (then refused) is fine. Router v3: a medical question the
    books lack (om-*) is meant to go to search (the books step says "I don't know"); refusing it or asking back
    also ends in a refusal, so any of those three is accepted."""
    if qid.startswith("om-"):
        return got in ("in_scope", "out_of_scope", "vague")
    return got == expected or (expected == "out_of_scope" and got == "vague")


def budget(mode: str) -> tuple[float, dict]:
    if "started_at" not in load_result():
        save("started_at", time.time())
    t0 = load_result()["started_at"]
    spent = A.gpu_spent(t0 - 60)
    total = spent["gptoss"] + spent["qwen"]
    print(f"0. phase GPU so far ${total:.3f} of ${HARD_STOP}; this step est. ${ESTIMATE[mode]}", flush=True)
    if total + ESTIMATE[mode] > HARD_STOP:
        sys.exit("   projected spend would pass the hard stop: not started")
    return t0, spent


def cost_since(t0: float, before: dict) -> dict:
    after = A.gpu_spent(t0 - 60)
    return {"gptoss": round(after["gptoss"] - before["gptoss"], 4), "qwen": round(after["qwen"] - before["qwen"], 4),
            "phase_total": round(after["gptoss"] + after["qwen"], 4)}


def new_trace(mode: str) -> Trace:
    path = TRACES / f"{mode}.jsonl"
    path.unlink(missing_ok=True)
    return Trace(path, f"{mode}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}")


# ---------- router A/B ----------

def router_ab():
    t0, before = budget("router_ab")
    tr = new_trace("router_ab")
    olds, news = old_items(), intent_items()
    msgs = [(it.id, it.question, "in_scope") for it in olds] + [(d["id"], d["question"], d["intent"]) for d in news]
    P.warm("gptoss")
    jobs = [(m, fs) for m in msgs for fs in (False, True)]
    t = time.perf_counter()
    with ThreadPoolExecutor(WORKERS) as ex:
        outs = list(ex.map(lambda j: G.route_message(j[0][1], j[1]), jobs))
    wall = time.perf_counter() - t
    res = {False: {}, True: {}}
    for (m, fs), (intent, reason, ok, meta) in zip(jobs, outs):
        res[fs][m[0]] = intent
        tr.log(m[0], "router", "intent", fewshot=fs, question=m[1], expected=m[2], intent=intent, reason=reason,
               json_ok=ok, **meta)
    A.stop("gptoss", t0 - 60)
    time.sleep(5)
    cost = cost_since(t0, before)

    def stats(fs):
        r = res[fs]
        blocks = [it.id for it in olds if r[it.id] != "in_scope"]
        acc = mean([float(accepted(d["intent"], r[d["id"]], d["id"])) for d in news])
        strict = mean([float(r[d["id"]] == d["intent"]) for d in news])
        by = {c: mean([float(accepted(c, r[d["id"]], d["id"])) for d in news if d["intent"] == c]) for c in PR.INTENTS}
        conf = Counter((d["intent"], r[d["id"]]) for d in news)
        return {"false_blocks_81": len(blocks), "false_block_ids": blocks,
                "false_block_intents": dict(Counter(r[i] for i in blocks)), "intent_acc_40": acc,
                "intent_acc_40_strict": strict,
                "acc_by_intent_40": by, "confusion_40": {f"{a}->{b}": n for (a, b), n in sorted(conf.items())},
                "json_ok": sum(o[2] for (m, f), o in zip(jobs, outs) if f == fs)}
    s = {"zero_shot": stats(False), "few_shot": stats(True)}
    z, f = s["zero_shot"], s["few_shot"]
    if f["false_blocks_81"] != z["false_blocks_81"]:
        winner = "few_shot" if f["false_blocks_81"] < z["false_blocks_81"] else "zero_shot"
    elif f["intent_acc_40"] != z["intent_acc_40"]:
        winner = "few_shot" if f["intent_acc_40"] > z["intent_acc_40"] else "zero_shot"
    else:
        winner = "zero_shot"
    for k, v in s.items():
        print(f"{k:10} false blocks on 81: {v['false_blocks_81']} {v['false_block_ids']}  "
              f"intent acc on 40: {v['intent_acc_40']} (strict {v['intent_acc_40_strict']})  "
              f"by intent {v['acc_by_intent_40']}")
        print(f"           confusion: {v['confusion_40']}")
    print(f"winner (rule fixed before the run): {winner}; wall {wall:.0f}s; GPU ${cost['gptoss']:.3f}, "
          f"phase ${cost['phase_total']:.3f}")
    save("router_ab", {"run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "run_id": tr.run_id,
                       "rule": "fewer false blocks on 81 > higher intent accuracy on 40 (out_of_scope->vague "
                               "accepted) > zero-shot",
                       "winner": winner, "results": s, "calls": len(jobs), "wall_s": round(wall),
                       "intents": {"zero_shot": res[False], "few_shot": res[True]},
                       "router_prompt": PR.ROUTER_RULES, "router_version": "v3 intent only", "shots": len(PR.ROUTER_SHOTS),
                       "model": MODELS["gptoss"]["repo"], "revision": MODELS["gptoss"]["revision"],
                       "gpu_usd": cost["gptoss"], "phase_gpu_usd": cost["phase_total"]})


# ---------- full graph runs ----------

def sim_user(hidden: str, message: str, questions: list[dict]) -> tuple[dict, dict]:
    qcl, qmodel = P.client("qwen"), P.E["QWEN_MODEL"]
    qtext = "\n".join(f"{i}. {q['question']} Options: " + "; ".join(o for o in q["options"] if o != PR.OTHER)
                      for i, q in enumerate(questions, start=1))
    t = time.perf_counter()
    r = qcl.chat.completions.create(
        model=qmodel, temperature=0, max_tokens=600,
        response_format={"type": "json_schema", "json_schema": {"name": "answers", "schema": SIM_SCHEMA}},
        messages=[{"role": "user", "content": SIM_USER.format(hidden=hidden, message=message, questions=qtext)}])
    try:
        raw = json.loads(r.choices[0].message.content or "")["answers"]
        ok = True
    except Exception:
        raw, ok = [], False
    by_n = {a.get("question_number"): a for a in raw}
    answers = []
    for i, q in enumerate(questions, start=1):
        a = by_n.get(i, {})
        opts = {o.lower(): o for o in q["options"] if o != PR.OTHER}
        sel = [opts[s.lower()] for s in a.get("selected", []) if s.lower() in opts]
        other = " ".join(str(a.get("other", "")).split()[:6])
        if other:
            sel.append(PR.OTHER)
        answers.append({"selected": sel, "other": other})
    return {"answers": answers}, {"json_ok": ok, "s": round(time.perf_counter() - t, 2)}


def run_one(graph, tr: Trace, qid: str, message: str, hidden: str | None, thread: str | None = None) -> dict:
    cfg = {"configurable": {"thread_id": thread or f"{tr.run_id}:{qid}"}}
    t = time.perf_counter()
    out = graph.invoke(G.start_state(qid, message), cfg)
    asks = []
    while out.get("__interrupt__") and len(asks) < 2:
        payload = out["__interrupt__"][0].value
        asks.append(payload["questions"])
        if hidden is None:  # a vague-routed message with no scripted student: answer "Other" with the message itself
            reply, meta = {"answers": [{"selected": [PR.OTHER], "other": message} for _ in payload["questions"]]}, {}
        else:
            reply, meta = sim_user(hidden, message, payload["questions"])
        tr.log(qid, "sim_user", "reply", eval_side=True, answers=reply["answers"], **meta)
        out = graph.invoke(Command(resume=reply), cfg)
    return {"state": out, "asks": asks, "wall_s": round(time.perf_counter() - t, 2)}


def rules_ok(questions: list[dict]) -> bool:
    return (1 <= len(questions) <= 3 and all(q["multiselect"] and q["options"][-1] == PR.OTHER
                                             and 2 <= len(q["options"]) - 1 <= 4 for q in questions))


def readable(path: Path, tr: Trace, ids: list[str], msgs: dict):
    lines = [f"# Phase 13 agent trace ({tr.run_id}). Git-ignored: holds questions and answers.\n"]
    for qid in ids:
        lines.append(f"## {qid}: {msgs[qid]}\n")
        for e in tr.events(qid):
            d = {k: v for k, v in e.items() if k not in ("seq", "ts", "run_id", "qid", "node", "action")}
            short = {k: v for k, v in d.items() if k in ("intent", "reason", "override", "decision", "questions",
                                                         "answers", "question", "reply", "idk", "answer", "searches",
                                                         "top5", "rule_fixes", "depends", "message")}
            if "top5" in short:
                short["top5"] = [c["stamp"] for c in short["top5"]]
            lines.append(f"- **{e['node']}.{e['action']}** {json.dumps(short, ensure_ascii=False)}")
        lines.append("")
    path.write_text("\n".join(lines))


def run_graph(mode: str):
    t0, before = budget(mode)
    tr = new_trace(mode)
    G.set_trace(tr)
    old_by = {it.id: it for it in old_items()}
    news = intent_items()
    if mode == "smoke":
        news = [d for d in news if d["id"] in SMOKE_IDS] + [{"id": i, "intent": "in_scope", "question": old_by[i].question}
                                                             for i in SMOKE_OLD]
    elif mode == "tune_vague":
        news = [d for d in news if d["intent"] == "vague"]
    ab = load_result().get("router_ab")
    if not ab:
        sys.exit("run router_ab first (it picks few-shot vs zero-shot)")
    G.ROUTER_FEWSHOT = ab["winner"] == "few_shot"
    print(f"1. router: {ab['winner']} (from router_ab); {len(news)} messages through the graph", flush=True)

    graph = G.build()
    P.warm("gptoss")
    P.warm("qwen")
    T.notes()
    t = time.perf_counter()
    with ThreadPoolExecutor(WORKERS) as ex:
        runs = list(ex.map(lambda d: run_one(graph, tr, d["id"], d["question"],
                                             old_by[d["hidden_id"]].question if d.get("hidden_id") else None), news))
    w_graph = time.perf_counter() - t
    print(f"2. graph runs done in {w_graph:.0f}s", flush=True)

    # judge the vague items' final answers against the real question (Qwen3-32B, Phase 11 GRADE prompt)
    vague = [(d, r) for d, r in zip(news, runs) if d["intent"] == "vague"]
    qcl, qmodel = P.client("qwen"), P.E["QWEN_MODEL"]

    def judge(dr):
        d, r = dr
        it, ans = old_by[d["hidden_id"]], r["state"].get("answer")
        if not ans or T.is_idk(ans):
            return 0.0
        return A.grade_one(qcl, qmodel, it.question, it.ground_truth, ans)
    t = time.perf_counter()
    with ThreadPoolExecutor(WORKERS) as ex:
        vcorr = list(ex.map(judge, vague))
    w_judge = time.perf_counter() - t
    for (d, r), c in zip(vague, vcorr):
        tr.log(d["id"], "eval", "judge", eval_side=True, hidden_id=d["hidden_id"], correctness=c)
    if mode in ("tune", "tune_vague"):
        A.stop("gptoss", t0 - 60)
        A.stop("qwen", t0 - 60)
        time.sleep(5)
    cost = cost_since(t0, before)

    # per-item rows (no text)
    rows = []
    vc = {d["id"]: c for (d, _), c in zip(vague, vcorr)}
    for d, r in zip(news, runs):
        st = r["state"]
        intents = [s["intent"] for s in st.get("steps", []) if s["node"] == "router"]
        row = {"id": d["id"], "expected": d["intent"], "first_intent": intents[0] if intents else None,
               "intents": intents, "route": st.get("route", []), "asked": len(r["asks"]),
               "clarify_rules_ok": all(rules_ok(q) for q in r["asks"]) if r["asks"] else None,
               "n_questions": [len(q) for q in r["asks"]], "n_options": [[len(x["options"]) - 1 for x in q] for q in r["asks"]],
               "crag_fired": bool(st.get("crag_fired")), "idk": bool(st.get("answer")) and T.is_idk(st["answer"]),
               "fixed_reply_ok": (st.get("reply") == PR.GREETING) if d["intent"] == "chat" else
                                 ((st.get("reply") in (PR.REFUSAL, PR.UNCLEAR) and not st.get("answer"))
                                  or (d["id"].startswith("om-") and bool(st.get("answer")) and T.is_idk(st["answer"])))
                                 if d["intent"] == "out_of_scope" else None,
               "correctness": vc.get(d["id"]), "wall_s": r["wall_s"]}
        rows.append(row)
    readable(TRACES / f"{mode}.md", tr, [d["id"] for d in news], {d["id"]: d["question"] for d in news})

    acc = mean([float(accepted(r["expected"], r["first_intent"], r["id"])) for r in rows])
    strict = mean([float(r["first_intent"] == r["expected"]) for r in rows])
    by = {c: mean([float(accepted(c, r["first_intent"], r["id"])) for r in rows if r["expected"] == c]) for c in PR.INTENTS}
    conf = Counter((r["expected"], r["first_intent"]) for r in rows)
    vrows = [r for r in rows if r["expected"] == "vague"]
    summ = {"n": len(rows), "intent_acc": acc, "intent_acc_strict": strict, "acc_by_intent": by,
            "out_of_scope_refused_after_clarify": sum(r["expected"] == "out_of_scope" and r["asked"] > 0
                                                      and bool(r["fixed_reply_ok"]) for r in rows),
            "confusion": {f"{a}->{b}": n for (a, b), n in sorted(conf.items())},
            "vague": {"n": len(vrows), "asked_back": sum(r["asked"] > 0 for r in vrows),
                      "clarify_rules_ok": sum(bool(r["clarify_rules_ok"]) for r in vrows if r["asked"]),
                      "after_clarify_in_scope": sum(len(r["intents"]) > 1 and r["intents"][1] == "in_scope" for r in vrows),
                      "correctness": mean([r["correctness"] for r in vrows]),
                      "correctness_when_asked": mean([r["correctness"] for r in vrows if r["asked"]]),
                      "idk": sum(r["idk"] for r in vrows)},
            "fixed_replies_ok": {c: sum(bool(r["fixed_reply_ok"]) for r in rows if r["expected"] == c)
                                 for c in ("chat", "out_of_scope")},
            "in_scope_casual": {"n": sum(r["expected"] == "in_scope" for r in rows),
                                "answered": sum(r["expected"] == "in_scope" and "answer" in r["route"] and not r["idk"]
                                                for r in rows)},
            "wall_s_by_path_median": {p: statistics.median([r["wall_s"] for r in rows if r["route"] and r["route"][-1] == p])
                                      for p in {r["route"][-1] for r in rows if r["route"]}}}

    # the 81 earlier questions: router intents from router_ab (winner), saved Phase 12b scores
    saved = {r["id"]: r for r in json.loads(SAVED_12B.read_text())["tune"]["per_question"]}
    win = ab["intents"][ab["winner"]]
    old_rows = []
    for qid, it in old_by.items():
        to_search = win[qid] == "in_scope"
        s = saved[qid]
        c = s["correct_crag"] if to_search else (0.0 if s["answerable"] else 1.0)  # a blocked no-answer still declines
        old_rows.append({"id": qid, "router_intent": win[qid], "to_search": to_search, "correct_agent": c,
                         "correct_pipeline_12b": s["correct_crag"], "answerable": s["answerable"]})
    old = {"n": len(old_rows), "false_blocks": [r["id"] for r in old_rows if not r["to_search"]],
           "correct_agent": mean([r["correct_agent"] for r in old_rows]),
           "correct_pipeline_12b": mean([r["correct_pipeline_12b"] for r in old_rows]),
           "tune_60_agent": mean([r["correct_agent"] for r in old_rows if r["id"] in
                                  {it.id for it in load_golden(str(GOLDEN / OLD_SETS[0]))}])}

    print(f"\nintent accuracy (40): {acc} (strict {strict})  by intent {by}\nconfusion: {summ['confusion']}")
    print(f"vague: asked {summ['vague']['asked_back']}/{len(vrows)}, rules ok {summ['vague']['clarify_rules_ok']}, "
          f"then in_scope {summ['vague']['after_clarify_in_scope']}, correctness {summ['vague']['correctness']}, "
          f"idk {summ['vague']['idk']}")
    print(f"fixed replies ok: {summ['fixed_replies_ok']} (out of scope refused after clarifying: "
          f"{summ['out_of_scope_refused_after_clarify']}); casual in-scope answered "
          f"{summ['in_scope_casual']['answered']}/{summ['in_scope_casual']['n']}")
    print(f"81 earlier: false blocks {old['false_blocks']}; agent correctness {old['correct_agent']} "
          f"(pipeline alone {old['correct_pipeline_12b']})")
    print(f"wall: graph {w_graph:.0f}s, judge {w_judge:.0f}s; median per path {summ['wall_s_by_path_median']}")
    print(f"GPU this step: gpt-oss ${cost['gptoss']:.3f}, qwen ${cost['qwen']:.3f}; phase ${cost['phase_total']:.3f} of ${HARD_STOP}")
    print(f"trace: {tr.path} ({len(tr.events())} events) + {TRACES / f'{mode}.md'}")
    save(f"agent_{mode}", {"run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "run_id": tr.run_id,
                           "router": ab["winner"], "intent_40": summ, "earlier_81": old, "rows_40": rows,
                           "rows_81": old_rows, "walls_s": {"graph": round(w_graph), "judge": round(w_judge)},
                           "sim_user": "Qwen3-32B (eval side only)", "judge": "Qwen3-32B, Phase 11 GRADE prompt",
                           "gpu_usd": cost})


# ---------- conversation memory ----------

def run_memory():
    t0, before = budget("memory")
    tr = new_trace("memory")
    G.set_trace(tr)
    ab = load_result().get("router_ab")
    G.ROUTER_FEWSHOT = ab["winner"] == "few_shot"
    old_by = {it.id: it for it in old_items()}
    convs = [json.loads(line) for line in MEMORY_SET.read_text().splitlines() if line.strip()]
    print(f"1. router: {ab['winner']}; {len(convs)} two-turn conversations", flush=True)
    graph = G.build()
    P.warm("gptoss")
    P.warm("qwen")
    T.notes()

    def converse(c):
        thread = f"{tr.run_id}:{c['id']}"
        hidden = old_by[c["hidden_id"]].question
        t1 = run_one(graph, tr, f"{c['id']}/t1", c["turn1"], None, thread)
        t2 = run_one(graph, tr, f"{c['id']}/t2", c["turn2"], hidden, thread)
        return t1, t2
    t = time.perf_counter()
    with ThreadPoolExecutor(WORKERS) as ex:
        runs = list(ex.map(converse, convs))
    w_graph = time.perf_counter() - t
    print(f"2. conversations done in {w_graph:.0f}s", flush=True)

    qcl, qmodel = P.client("qwen"), P.E["QWEN_MODEL"]

    def judge(cr):
        c, (_, t2) = cr
        it, ans = old_by[c["hidden_id"]], t2["state"].get("answer")
        if not ans or T.is_idk(ans):
            return 0.0
        return A.grade_one(qcl, qmodel, it.question, it.ground_truth, ans)
    with ThreadPoolExecutor(WORKERS) as ex:
        corr = list(ex.map(judge, zip(convs, runs)))
    A.stop("gptoss", t0 - 60)
    A.stop("qwen", t0 - 60)
    time.sleep(5)
    cost = cost_since(t0, before)

    rows = []
    for c, (t1, t2), k in zip(convs, runs, corr):
        st = t2["state"]
        rw = next((x for x in st.get("steps", []) if x["node"] == "rewrite"), {})
        tr.log(f"{c['id']}/t2", "eval", "judge", eval_side=True, hidden_id=c["hidden_id"], correctness=k)
        rows.append({"id": c["id"], "kind": c["kind"], "depends": bool(rw.get("depends")),
                     "unchanged": st.get("standalone") == c["turn2"], "route_t1": t1["state"].get("route", []),
                     "route_t2": st.get("route", []), "asked_t2": len(t2["asks"]),
                     "history_turns": len(st.get("history") or []), "correctness": k,
                     "wall_s": [t1["wall_s"], t2["wall_s"]]})
    fu = [r for r in rows if r["kind"] == "follow_up"]
    sw = [r for r in rows if r["kind"] == "switch"]
    summ = {"follow_up": {"n": len(fu), "depends_true": sum(r["depends"] for r in fu),
                          "correctness": mean([r["correctness"] for r in fu])},
            "switch": {"n": len(sw), "depends_false": sum(not r["depends"] for r in sw),
                       "unchanged": sum(r["unchanged"] for r in sw),
                       "correctness": mean([r["correctness"] for r in sw])}}
    ids = [f"{c['id']}/{t}" for c in convs for t in ("t1", "t2")]
    msgs = {f"{c['id']}/{t}": c[f"turn{t[-1]}"] for c in convs for t in ("t1", "t2")}
    readable(TRACES / "memory.md", tr, ids, msgs)
    print(f"follow-ups: depends {summ['follow_up']['depends_true']}/{len(fu)}, correctness {summ['follow_up']['correctness']}")
    print(f"switches: depends=false {summ['switch']['depends_false']}/{len(sw)}, unchanged {summ['switch']['unchanged']}, "
          f"correctness {summ['switch']['correctness']}")
    print(f"GPU this step: gpt-oss ${cost['gptoss']:.3f}, qwen ${cost['qwen']:.3f}; phase ${cost['phase_total']:.3f} of ${HARD_STOP}")
    print(f"trace: {tr.path} ({len(tr.events())} events) + {TRACES / 'memory.md'}")
    save("agent_memory", {"run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "run_id": tr.run_id,
                          "router": ab["winner"], "summary": summ, "rows": rows, "wall_s": round(w_graph),
                          "history_turns": PR.HISTORY_TURNS, "reply_chars": PR.REPLY_CHARS,
                          "rewrite_prompt": PR.REWRITE_SYSTEM, "sim_user": "Qwen3-32B (eval side only)",
                          "judge": "Qwen3-32B, Phase 11 GRADE prompt", "gpu_usd": cost})


# ---------- the test split (once) ----------

def run_test():
    t0, before = budget("test")
    tr = new_trace("test")
    G.set_trace(tr)
    ab = load_result().get("router_ab")
    G.ROUTER_FEWSHOT = ab["winner"] == "few_shot"
    items = load_golden(str(TEST_SET))
    print(f"1. router: {ab['winner']}; TEST split, {len(items)} questions through the whole agent", flush=True)
    graph = G.build()
    P.warm("gptoss")
    P.warm("qwen")
    T.notes()
    t = time.perf_counter()
    with ThreadPoolExecutor(WORKERS) as ex:
        runs = list(ex.map(lambda it: run_one(graph, tr, it.id, it.question, it.question), items))
    w_graph = time.perf_counter() - t
    print(f"2. graph runs done in {w_graph:.0f}s", flush=True)
    qcl, qmodel = P.client("qwen"), P.E["QWEN_MODEL"]

    def score(pair):
        it, r = pair
        ans = r["state"].get("answer")
        declined = not ans or T.is_idk(ans)
        if it.question_type == "no_answer":
            return 1.0 if declined else 0.0
        if declined:
            return 0.0
        return A.grade_one(qcl, qmodel, it.question, it.ground_truth, ans)
    t = time.perf_counter()
    with ThreadPoolExecutor(WORKERS) as ex:
        corr = list(ex.map(score, zip(items, runs)))
    w_judge = time.perf_counter() - t
    A.stop("gptoss", t0 - 60)
    A.stop("qwen", t0 - 60)
    time.sleep(5)
    cost = cost_since(t0, before)

    rows = []
    for it, r, c in zip(items, runs, corr):
        st = r["state"]
        intents = [x["intent"] for x in st.get("steps", []) if x["node"] == "router"]
        ans = st.get("answer")
        tr.log(it.id, "eval", "judge", eval_side=True, correctness=c)
        rows.append({"id": it.id, "category": it.id.split("-")[0], "book": it.source_doc,
                     "answerable": it.question_type != "no_answer", "intents": intents, "route": st.get("route", []),
                     "asked": len(r["asks"]), "crag_fired": bool(st.get("crag_fired")),
                     "declined": not ans or T.is_idk(ans), "correct": c, "wall_s": r["wall_s"]})
    readable(TRACES / "test.md", tr, [it.id for it in items], {it.id: it.question for it in items})
    ans_rows = [r for r in rows if r["answerable"]]
    cats = sorted({r["category"] for r in rows})
    summ = {"n": len(rows), "correctness": mean([r["correct"] for r in rows]),
            "correctness_answerable": mean([r["correct"] for r in ans_rows]),
            "abstention_no_answer": mean([r["correct"] for r in rows if not r["answerable"]]),
            "false_refusal_rate": mean([float(r["declined"]) for r in ans_rows]),
            "by_category": {c: mean([r["correct"] for r in rows if r["category"] == c]) for c in cats},
            "router_not_search": [r["id"] for r in rows if r["intents"] and r["intents"][0] != "in_scope"],
            "asked_back": [r["id"] for r in rows if r["asked"]],
            "crag_fired": sum(r["crag_fired"] for r in rows),
            "misses": {r["id"]: r["correct"] for r in rows if r["correct"] < 1}}
    print(f"\nTEST correctness {summ['correctness']} (answerable {summ['correctness_answerable']}, no-answer declined "
          f"{summ['abstention_no_answer']}, false refusal {summ['false_refusal_rate']})")
    print(f"by category {summ['by_category']}")
    print(f"router did not send to search: {summ['router_not_search']}; asked back: {summ['asked_back']}; "
          f"CRAG fired {summ['crag_fired']}")
    print(f"misses {summ['misses']}")
    print(f"wall: graph {w_graph:.0f}s, judge {w_judge:.0f}s")
    print(f"GPU this step: gpt-oss ${cost['gptoss']:.3f}, qwen ${cost['qwen']:.3f}; phase ${cost['phase_total']:.3f} of ${HARD_STOP}")
    print(f"trace: {tr.path} ({len(tr.events())} events) + {TRACES / 'test.md'}")
    save("agent_test", {"run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "run_id": tr.run_id,
                        "split": "golden_mbbs_test_v1", "router": ab["winner"], "summary": summ, "rows": rows,
                        "walls_s": {"graph": round(w_graph), "judge": round(w_judge)},
                        "judge": "Qwen3-32B, Phase 11 GRADE prompt", "gpu_usd": cost})


if __name__ == "__main__":
    mode = sys.argv[1]
    {"router_ab": router_ab, "memory": run_memory, "test": run_test}.get(mode, lambda: run_graph(mode))()
