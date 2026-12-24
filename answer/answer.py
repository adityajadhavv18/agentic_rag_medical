"""Phase 11: the answer layer and the first answer accuracy (TUNE only; the test split is never run here).

    question -> retrieval/retrieve.py (hybrid + graph on the notes collection, RRF, gpt-oss-20b reranker) -> top 5
             -> gpt-oss-20b writes the answer from those 5 passages only, citing them like [2]
             -> the fixed judge Qwen3-32B grades it through the eval harness

Each passage is shown as "[n] <stamp> (p. <printed pages>)" + its `text` (tables as HTML). The harness gets exactly
those blocks as the contexts, so faithfulness is judged on what the model read (and retrieval_scores still finds the
evidence inside them). Citations [n] are mapped to book + printed pages in the saved answers.

Scores (harness score_run + one extra, as in the cricket answer.py):
  correctness        Qwen3-32B vs the golden reference: correct 1 / partial 0.5 / wrong 0 (GRADE prompt, unchanged
                     from cricket). An answerable question that was declined = 0, decided in code. A no-answer
                     question's correctness = the harness abstention score.
  faithfulness, answer_relevancy, context_precision, context_recall   RAGAS 0.3.1 with the same judge
  abstention         the 7 no-answer questions declined?   false_refusal_rate   answerable questions declined
Everything is sent concurrently (WORKERS at a time): reranks, answers, and the judge calls.
Latency per question = local search + rerank + answer, measured while WORKERS questions run at once.

Cost: GPU seconds from the Modal lifecycle logs (gpt-oss L4 + Qwen L40S), checked against the $2 hard stop before the
full run; containers are stopped as soon as their part is done.

    uv run answer/answer.py smoke       # 5 TUNE questions, end to end; leaves both servers warm for the full run
    uv run answer/answer.py tune        # all 60 TUNE questions

Outputs: results/phase11_answers_tune.json (settings, scores, cost, latency; no book text; committable),
data/answers/ (questions, answers, contexts; git-ignored).
"""

import json
import re
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for p in ("llm", "retrieval", "ingest", "kg"):
    sys.path.insert(0, str(ROOT / p))

import pilot as P  # noqa: E402  (first: points the harness judge at Qwen before eval_harness is imported)
import retrieve as R  # noqa: E402
from eval_harness import load_golden  # noqa: E402
from eval_harness.metrics import is_refusal, score_run  # noqa: E402
from eval_harness.schema import PipelineOutput, QuestionResult  # noqa: E402
from modal_llm import MODELS, usage  # noqa: E402

GOLDEN = ROOT / "data" / "golden" / "golden_mbbs_tune_v1.jsonl"
OUT = ROOT / "data" / "answers"
RESULT = ROOT / "results" / "phase11_answers_tune.json"
WORKERS = 32
MAX_TOKENS = 2048
HARD_STOP = 2.00
SMOKE_IDS = ["sim-kh-02", "tab-pk-01", "mp-dh-03", "xb-04", "na-08"]  # one per kind incl. cross-book + no-answer
NO_ANSWER = "I don't know based on the provided documents."

ANSWER_SYSTEM = f"""You are a study assistant for an MBBS student. Answer the question using ONLY the numbered textbook
passages. Answer every part of the question in 2-6 sentences or a short list, using the books' own terms, numbers and
doses. After each sentence or list item, cite the passage(s) it comes from, like [1] or [2][3]. Do not add facts that
are not in the passages. If the passages do not contain the answer, reply exactly: "{NO_ANSWER}" """

GRADE = """Question: {question}
Reference answer: {reference}
Answer given: {answer}

Judge only the facts the QUESTION asks for; the reference may add details the question didn't ask about, and an
answer may leave those out. Extra details in the answer are fine unless they contradict the reference. An answer
that declines ("I don't know") is wrong. Reply with exactly one word: correct (every asked-for part right), partial
(some asked-for parts right, others wrong or missing), or wrong (the asked-for facts are wrong or missing)."""
GRADES = {"correct": 1.0, "partial": 0.5, "wrong": 0.0}
CATS = {"sim": "simple", "ex": "exact term", "tab": "table", "fig": "figure", "mp": "multi-part", "xb": "cross-book",
        "na": "no-answer"}
BOOKS = ["park_psm", "khurana_ophthal", "dhingra_ent", "bardale_fmt"]


def pages(c: dict) -> str:
    p = [x for x in (c.get("printed_pages") or []) if x is not None]
    return f"p. {p[0]}" if len(set(p)) == 1 else f"pp. {p[0]}-{p[-1]}" if p else "p. ?"


def block(c: dict) -> str:
    return f"{c['stamp']} ({pages(c)})\n{c['text']}"


def fix_markers(text: str) -> str:
    """gpt-oss sometimes cites in its training format 【1】 or 【1†…】 instead of the asked-for [1]
    (1 of 16 live answers on 2026-12-24; ~30 markers in the TUNE outputs). Rewrite to [1] before reading citations."""
    return re.sub(r"【(\d{1,3})(?:†[^】]*)?】", r"[\1]", text)


def answer_one(cl, model: str, question: str, chunks: list[dict]) -> dict:
    ctx = "\n\n".join(f"[{i}] {block(c)}" for i, c in enumerate(chunks, start=1))
    t = time.perf_counter()
    r = cl.chat.completions.create(
        model=model, temperature=0, max_tokens=MAX_TOKENS, reasoning_effort="low",
        messages=[{"role": "system", "content": ANSWER_SYSTEM},
                  {"role": "user", "content": f"Passages:\n\n{ctx}\n\nQuestion: {question}"}])
    text = fix_markers((r.choices[0].message.content or "").strip())
    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text) if 1 <= int(n) <= len(chunks)})
    return {"answer": text, "finish": r.choices[0].finish_reason, "answer_s": round(time.perf_counter() - t, 2),
            "tokens_in": r.usage.prompt_tokens, "tokens_out": r.usage.completion_tokens,
            "citations": [{"n": n, "book_id": chunks[n - 1]["book_id"], "pages": pages(chunks[n - 1]),
                           "chunk_id": chunks[n - 1]["chunk_id"]} for n in cited]}


def answer_one_stream(cl, model: str, question: str, chunks: list[dict], on_text) -> dict:
    """answer_one, streamed (live app, 2026-12-16): the same prompt and settings, but the visible answer text is
    passed to on_text(piece) as gpt-oss writes it (its hidden reasoning is never passed on). Returns exactly
    what answer_one returns. answer_one itself is unchanged, so all evaluations still describe the same call."""
    ctx = "\n\n".join(f"[{i}] {block(c)}" for i, c in enumerate(chunks, start=1))
    t = time.perf_counter()
    stream = cl.chat.completions.create(
        model=model, temperature=0, max_tokens=MAX_TOKENS, reasoning_effort="low",
        messages=[{"role": "system", "content": ANSWER_SYSTEM},
                  {"role": "user", "content": f"Passages:\n\n{ctx}\n\nQuestion: {question}"}],
        stream=True, stream_options={"include_usage": True})
    parts, finish, usage = [], None, None
    for ch in stream:
        if ch.usage is not None:
            usage = ch.usage
        if not ch.choices:
            continue
        piece = ch.choices[0].delta.content  # visible text only; reasoning arrives in another field
        if piece:
            parts.append(piece)
            on_text(piece)
        finish = ch.choices[0].finish_reason or finish
    text = fix_markers("".join(parts).strip())
    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text) if 1 <= int(n) <= len(chunks)})
    return {"answer": text, "finish": finish, "answer_s": round(time.perf_counter() - t, 2),
            "tokens_in": usage.prompt_tokens if usage else None, "tokens_out": usage.completion_tokens if usage else None,
            "citations": [{"n": n, "book_id": chunks[n - 1]["book_id"], "pages": pages(chunks[n - 1]),
                           "chunk_id": chunks[n - 1]["chunk_id"]} for n in cited]}


def grade_one(cl, model: str, question: str, reference: str, answer: str) -> float:
    r = cl.chat.completions.create(
        model=model, temperature=0, max_tokens=3,
        messages=[{"role": "user", "content": GRADE.format(question=question, reference=reference, answer=answer)}])
    word = (r.choices[0].message.content or "").strip().lower()
    return next((v for k, v in GRADES.items() if word.startswith(k)), 0.0)


def stop(model: str, since: float):
    for u in usage(since):
        if u["model"] == model and u["running"]:
            subprocess.run(["uv", "run", "modal", "container", "stop", "-y", u["task"]], capture_output=True)
            print(f"   stopped {model} container {u['task']}", flush=True)


def gpu_spent(since: float) -> dict:
    rows = [u for u in usage(since) if u["model"] in ("gptoss", "qwen")]
    return {"gptoss": round(sum(u["gpu_usd"] for u in rows if u["model"] == "gptoss"), 4),
            "qwen": round(sum(u["gpu_usd"] for u in rows if u["model"] == "qwen"), 4),
            "containers": [{k: v for k, v in u.items() if k != "start"} for u in rows]}


def load_result() -> dict:
    return json.loads(RESULT.read_text()) if RESULT.exists() else {"phase": 11}


def save(key: str, value):
    r = load_result()
    r[key] = value
    RESULT.parent.mkdir(exist_ok=True)
    RESULT.write_text(json.dumps(r, indent=2))


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.mean(xs), 4) if xs else None


def run(mode: str):
    items = load_golden(str(GOLDEN))
    if mode == "smoke":
        items = [it for it in items if it.id in SMOKE_IDS]
    res0 = load_result()
    if "started_at" not in res0:
        save("started_at", time.time())
    t0 = load_result()["started_at"]
    spent = gpu_spent(t0 - 60)
    print(f"0. {len(items)} questions ({mode}); phase GPU so far ${spent['gptoss'] + spent['qwen']:.3f} "
          f"of the ${HARD_STOP} hard stop", flush=True)
    if spent["gptoss"] + spent["qwen"] + (0.9 if mode == "tune" else 0.3) > HARD_STOP:
        sys.exit("   projected spend would pass the hard stop: not started")

    # 1. answer model: reranks then answers, all concurrent
    P.warm("gptoss")
    t = time.perf_counter()
    rets = R.retrieve_many([it.question for it in items], workers=WORKERS)
    rerank_wall = time.perf_counter() - t
    cl, model = P.client("gptoss"), P.E["GPTOSS_MODEL"]
    t = time.perf_counter()
    with ThreadPoolExecutor(WORKERS) as ex:
        ans = list(ex.map(lambda a: answer_one(cl, model, a[0].question, a[1]["chunks"]), zip(items, rets)))
    answer_wall = time.perf_counter() - t
    print(f"1. {len(items)} retrievals in {rerank_wall:.0f}s, {len(items)} answers in {answer_wall:.0f}s "
          f"({WORKERS} at a time)", flush=True)
    if mode == "tune":
        stop("gptoss", t0 - 60)  # from t0: a warm container from the smoke run must be stopped too

    results = []
    for it, rt, a in zip(items, rets, ans):
        lat = rt["search_ms"] + (rt["rerank_s"] + a["answer_s"]) * 1000
        results.append(QuestionResult(
            golden_id=it.id, latency_ms=lat,
            output=PipelineOutput(answer=a["answer"], contexts=[block(c) for c in rt["chunks"]],
                                  context_ids=[c["book_id"] for c in rt["chunks"]],
                                  tokens_in=rt["tokens_in"] + a["tokens_in"],
                                  tokens_out=rt["tokens_out"] + a["tokens_out"])))

    # 2. judge: harness (RAGAS + abstention + refusal rule) and correctness, concurrent
    P.warm("qwen")
    t = time.perf_counter()
    summary = score_run(items, results, use_llm_judge=True)
    qcl, qmodel = P.client("qwen"), P.E["QWEN_MODEL"]

    def correctness(pair):
        it, res = pair
        if it.question_type == "no_answer":
            return res.scores.get("abstention", 0.0)
        if is_refusal(res.output.answer):
            return 0.0
        return grade_one(qcl, qmodel, it.question, it.ground_truth, res.output.answer)
    with ThreadPoolExecutor(WORKERS) as ex:
        corr = list(ex.map(correctness, zip(items, results)))
    judge_wall = time.perf_counter() - t
    print(f"2. judged in {judge_wall:.0f}s", flush=True)
    if mode == "tune":
        stop("qwen", t0 - 60)
        time.sleep(5)

    rows = []
    for it, res, rt, a, c in zip(items, results, rets, ans, corr):
        cat = it.id.split("-")[0]
        rows.append({"id": it.id, "category": cat, "book": it.source_doc, "correct": c,
                     **{k: res.scores.get(k) for k in ("faithfulness", "answer_relevancy", "context_precision",
                                                       "context_recall", "abstention", "refused", "evidence_recall")},
                     "latency_s": round(res.latency_ms / 1000, 2), "finish": a["finish"],
                     "n_citations": len(a["citations"]), "rerank_json_ok": rt["rerank_json_ok"]})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{mode}_answers.json").write_text(json.dumps(
        [{"id": it.id, "question": it.question, "reference": it.ground_truth, **a, "correct": c,
          "scores": res.scores, "seeds": rt["seeds"], "chunks": [c2["chunk_id"] for c2 in rt["chunks"]]}
         for it, res, rt, a, c in zip(items, results, rets, ans, corr)], indent=1, ensure_ascii=False))

    def group(rs):
        return {"n": len(rs), "correct": mean([r["correct"] for r in rs]),
                "faithfulness": mean([r["faithfulness"] for r in rs])}
    lat = sorted(r["latency_s"] for r in rows)
    cost = gpu_spent(t0 - 60)  # whole phase so far (smoke + this run), by container start
    gm, qm = MODELS["gptoss"], MODELS["qwen"]
    out = {
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "n_questions": len(items),
        "pipeline": {"retrieval": "retrieval/retrieve.py: hybrid + graph on medical_mbbs_notes_v1, RRF, gpt-oss-20b "
                                  "reranker, top 5", "answer_model": gm["repo"], "answer_revision": gm["revision"],
                     "answer_gpu": gm["gpu"], "temperature": 0, "reasoning_effort": "low", "max_tokens": MAX_TOKENS,
                     "context": "[n] stamp (pages) + chunk text", "no_answer_line": NO_ANSWER},
        "judge": {"model": qm["repo"], "revision": qm["revision"], "gpu": qm["gpu"],
                  "harness": "eval_harness.metrics.score_run (RAGAS 0.3.1 + abstention + refusal rule)",
                  "correctness": "cricket GRADE prompt, correct 1 / partial 0.5 / wrong 0"},
        "scores": {"correctness": mean([r["correct"] for r in rows]),
                   "correctness_answerable": mean([r["correct"] for r in rows if r["category"] != "na"]),
                   **{k: summary.get(k) for k in ("faithfulness", "answer_relevancy", "context_precision",
                                                  "context_recall", "abstention", "false_refusal_rate",
                                                  "evidence_recall", "evidence_mrr")}},
        "by_category": {CATS[c]: group([r for r in rows if r["category"] == c]) for c in CATS
                        if any(r["category"] == c for r in rows)},
        "by_book_excl_xb_na": {b: group([r for r in rows if r["book"] == b and r["category"] not in ("xb", "na")])
                               for b in BOOKS if any(r["book"] == b for r in rows)},
        "answers": {"finish_length": sum(r["finish"] == "length" for r in rows),
                    "no_citation": sum(r["n_citations"] == 0 and not r["refused"] and r["category"] != "na"
                                       for r in rows),
                    "rerank_json_ok": sum(r["rerank_json_ok"] for r in rows)},
        "latency_s": {"p50": statistics.median(lat), "p95": lat[max(0, int(round(0.95 * len(lat))) - 1)],
                      "max": lat[-1], "note": f"measured with {min(WORKERS, len(items))} questions in flight"},
        "walls_s": {"retrieval": round(rerank_wall), "answers": round(answer_wall), "judge": round(judge_wall)},
        "gpu_usd_phase_so_far": {"gptoss": cost["gptoss"], "qwen": cost["qwen"],
                                 "total": round(cost["gptoss"] + cost["qwen"], 4)},
        "containers": cost["containers"], "per_question": rows,
    }
    save(mode, out)
    print(json.dumps({k: out[k] for k in ("scores", "by_category", "answers", "latency_s", "walls_s", "gpu_usd_phase_so_far")},
                     indent=1))


if __name__ == "__main__":
    run(sys.argv[1])
