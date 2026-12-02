"""Phase 9: one contextual note per chunk (his choices, 2026-12-02: "go with your recommendations").

A note is 1-2 sentences (< 60 words) that says what the chunk is about, written with its section in view, so a chunk
that says "it" or "the drug" gets the names spelled out. It is added to the search text of a new Qdrant collection
(ingest/qdrant_ingest.py --notes); the answer model still reads only the chunk `text` in this phase.

Worker: Qwen3-14B-FP8 on Modal (class Qwen14), non-thinking, temperature 0, max 160 tokens, 64 requests at once,
chunks in reading (section) order so siblings share the prompt prefix (instructions + section window) in vLLM's cache.
Section context = the chunk's fixed 6,000-character window of its section (Phase 7 v2).

Prompt v3 = Phase 7's note prompt with the instructions first (shared prefix) and one more rule: use only numbers that
appear in the section or chunk. Code checks every note:
  starts_this    note starts with "This chunk/section/passage/table/text/excerpt" (14% in the Phase 7 pilot)
  numbers_ok     every number in the note appears in the label, section or chunk (catches made-up doses/figures)
A note failing either check is asked again once, with the problem named. If the second note still has a number that
is not in the source, the chunk gets no note (indexed as before); a "This ..." start alone is kept and flagged.

    uv run notes/notes.py pilot     # Phase 7's 30 + 120 section-ordered chunks -> checks + projection; if checks pass
                                    # (starts_this <= 2%, numbers_ok >= 97%, projected <= $2.5) it goes on to `run`
    caffeinate -i uv run notes/notes.py run    # all 12,271 text + table chunks, resumable, cost guard
    uv run notes/notes.py status    # stats -> results/phase9_notes.json ; eye sample -> data/notes/eye_notes.md

Outputs: data/notes/notes_v1.jsonl (book text, git-ignored), results/phase9_notes.json (numbers only).
"""

import hashlib
import json
import random
import re
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "llm"))
import pilot as P  # noqa: E402
from modal_llm import GPU_USD_PER_H, MODELS, usage  # noqa: E402

OUT = ROOT / "data" / "notes"
NOTES = OUT / "notes_v1.jsonl"
RESULT = ROOT / "results" / "phase9_notes.json"
WORKER = "qwen14"
VERSION = "v3"
SECTION = {"section": "fixed", "section_chars": 6000}
WORKERS, MAX_TOKENS = 64, 160
NOTES_BUDGET = 2.50  # $ for the notes run (pilot + full); the guard stops the run if the projection goes above
GUARD_AFTER = 1000
AUTO = {"starts_this_max": 0.02, "numbers_ok_min": 0.97, "projected_max": NOTES_BUDGET}
SEED = 20261202

PROMPT = """Write a short note for one chunk of a medical textbook. The search index already labels the chunk with
its book, chapter and heading path (the label below). The note must tell THIS chunk apart from the other chunks of the
same section:
- 1-2 sentences, under 60 words.
- Start with the topic itself. Never start with "This chunk", "This section" or "This passage".
- Cover the chunk from its first sentence to its last.
- Name the specific diseases, drugs, organisms, tests, signs, numbers and doses it gives.
- Replace "it", "this disease", "the drug" with the names they stand for, using the section.
- For a table: what it lists (its rows and columns).
- Use only facts in the section and the chunk. Use only numbers that appear there. Never add outside facts or
  mention other books.
- Don't repeat the label.
Answer only with the note.

<section>
{section}
</section>
<label>
{label}
</label>
<chunk>
{chunk}
</chunk>"""

RETRY = """Your note:
{note}

Problem: {problem}
Write the note again, following every rule. Answer only with the note."""

STARTS_THIS = re.compile(r"(?i)^\W*(this|the) (chunk|section|passage|table|text|excerpt)\b")
NUM = re.compile(r"\d+(?:[.,:/]\d+)*")


def numbers(s: str) -> set[str]:
    return {n.replace(",", "") for n in NUM.findall(s)}


def check(note: str, source: str) -> dict:
    missing = sorted(numbers(note) - numbers(source))
    return {"starts_this": bool(STARTS_THIS.match(note)), "numbers_ok": not missing, "missing_numbers": missing}


def note_chunks() -> list[dict]:
    return [c for c in P.load_chunks() if c["type"] in ("text", "table")]


def sections(chunks: list[dict]) -> dict:
    by = {}
    for c in chunks:
        by.setdefault(P.section_key(c), []).append(c)
    return by


def call(cl, served: str, c: dict, by_section: dict) -> dict:
    t0 = time.perf_counter()
    section = P.section_text(c, by_section, SECTION)
    chunk = P.passage(c)
    source = "\n".join([c["stamp"], section, chunk])
    msgs = [{"role": "user", "content": PROMPT.format(section=section, label=c["stamp"], chunk=chunk)}]
    r = cl.chat.completions.create(model=served, temperature=0, max_tokens=MAX_TOKENS, messages=msgs)
    first = r.choices[0].message.content.strip()
    tin, tout, finish = r.usage.prompt_tokens, r.usage.completion_tokens, r.choices[0].finish_reason
    chk = check(first, source)
    note, retried = first, False
    if chk["starts_this"] or not chk["numbers_ok"]:
        problems = []
        if chk["starts_this"]:
            problems.append('it starts with "This ..."; start with the topic itself')
        if not chk["numbers_ok"]:
            problems.append(f"these numbers are not in the section or chunk: {', '.join(chk['missing_numbers'])}")
        r2 = cl.chat.completions.create(
            model=served, temperature=0, max_tokens=MAX_TOKENS,
            messages=msgs + [{"role": "assistant", "content": first},
                             {"role": "user", "content": RETRY.format(note=first, problem="; ".join(problems))}])
        note, retried = r2.choices[0].message.content.strip(), True
        tin, tout, finish = tin + r2.usage.prompt_tokens, tout + r2.usage.completion_tokens, r2.choices[0].finish_reason
        chk = check(note, source)
    use = chk["numbers_ok"] and finish != "length" and bool(note)
    return {"chunk_id": c["chunk_id"], "note": note if use else None, "first": first, "retried": retried,
            "starts_this": chk["starts_this"], "numbers_ok": chk["numbers_ok"],
            "missing_numbers": chk["missing_numbers"], "finish": finish, "words": len(note.split()),
            "first_starts_this": bool(STARTS_THIS.match(first)), "first_numbers_ok": check(first, source)["numbers_ok"],
            "tokens_in": tin, "tokens_out": tout, "s": round(time.perf_counter() - t0, 2),
            "key": hashlib.sha1(f"{VERSION}\n{section}\n{chunk}".encode()).hexdigest()}


def stats(recs: list[dict]) -> dict:
    n = max(len(recs), 1)
    return {"chunks": len(recs), "with_note": sum(r["note"] is not None for r in recs),
            "no_note_numbers": sum(not r["numbers_ok"] for r in recs),
            "no_note_length": sum(r["finish"] == "length" for r in recs),
            "first_try_starts_this": round(sum(r["first_starts_this"] for r in recs) / n, 3),
            "first_try_numbers_ok": round(sum(r["first_numbers_ok"] for r in recs) / n, 3),
            "retried": round(sum(r["retried"] for r in recs) / n, 3),
            "final_starts_this": round(sum(r["starts_this"] for r in recs) / n, 3),
            "final_numbers_ok": round(sum(r["numbers_ok"] for r in recs) / n, 3),
            "words_median": statistics.median(r["words"] for r in recs) if recs else None,
            "words_max": max((r["words"] for r in recs), default=None),
            "over_60_words": sum(r["words"] > 60 for r in recs),
            "tokens_in_per_chunk": round(sum(r["tokens_in"] for r in recs) / n),
            "tokens_out_per_chunk": round(sum(r["tokens_out"] for r in recs) / n)}


def save_result(key: str, value):
    r = json.loads(RESULT.read_text()) if RESULT.exists() else {"phase": 9}
    r[key] = value
    RESULT.parent.mkdir(exist_ok=True)
    RESULT.write_text(json.dumps(r, indent=2))


def settings() -> dict:
    m = MODELS[WORKER]
    return {"model": m["repo"], "revision": m["revision"], "gpu": m["gpu"], "vllm_args": m["args"], "temperature": 0,
            "thinking": False, "prompt_version": VERSION, "max_tokens": MAX_TOKENS, "workers": WORKERS,
            "section_context": SECTION, "retry": "once, if starts_this or a number not in the source",
            "no_note_if": "a number still not in the source after the retry, or cut at max tokens"}


def stop_worker(since: float):
    for u in usage(since):
        if u["model"] == WORKER and u["running"]:
            subprocess.run(["modal", "container", "stop", "-y", u["task"]], capture_output=True)
            print(f"   stopped {u['task']}", flush=True)


def spent_notes() -> float:
    r = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    t0 = r.get("started_at")
    return sum(u["gpu_usd"] for u in usage(t0) if u["model"] == WORKER) if t0 else 0.0


def pilot():
    OUT.mkdir(parents=True, exist_ok=True)
    if not RESULT.exists() or "started_at" not in json.loads(RESULT.read_text()):
        save_result("started_at", time.time() - 60)
    chunks = note_chunks()
    by_section = sections(chunks)
    quality = P.pick_chunks(chunks)
    throughput = P.pick_throughput(chunks, by_section, {c["chunk_id"] for c in quality})
    print(f"1. pilot {VERSION}: quality {len(quality)}, throughput {len(throughput)} chunks", flush=True)
    t_boot = time.time()
    boot = P.warm(WORKER)
    cl, served = P.client(WORKER), P.E[f"{WORKER.upper()}_MODEL"]
    res, rows = {**settings(), "cold_start_s": round(boot)}, []
    for name, items in (("quality", quality), ("throughput", throughput)):
        t0 = time.perf_counter()
        with ThreadPoolExecutor(WORKERS) as pool:
            recs = list(pool.map(lambda c: call(cl, served, c, by_section), items))
        wall = time.perf_counter() - t0
        per = wall / len(items)
        res[name] = {**stats(recs), "wall_s": round(wall, 1), "s_per_chunk": round(per, 3),
                     "projected_usd": round(per * len(chunks) / 3600 * GPU_USD_PER_H[MODELS[WORKER]["gpu"]], 2)}
        rows += [{**r, "set": name} for r in recs]
        print(f"2. {name}: {wall:.0f}s wall", flush=True)
    with (OUT / "pilot_v3.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    both = stats(rows)
    proj = res["throughput"]["projected_usd"] + (time.time() - t_boot) / 3600 * GPU_USD_PER_H[MODELS[WORKER]["gpu"]]
    res["auto_continue_rule"] = AUTO
    res["checks"] = {"final_starts_this": both["final_starts_this"], "final_numbers_ok": both["final_numbers_ok"],
                     "projected_total_usd": round(proj, 2)}
    go = (both["final_starts_this"] <= AUTO["starts_this_max"] and both["final_numbers_ok"] >= AUTO["numbers_ok_min"]
          and proj <= AUTO["projected_max"])
    res["auto_continue"] = go
    save_result("pilot", res)
    print(json.dumps({k: v for k, v in res.items() if k not in ("vllm_args",)}, indent=1), flush=True)
    if go:
        print("3. checks pass -> full run", flush=True)
        run(warm=False)
    else:
        print("3. checks NOT passed -> stopping for his decision", flush=True)
        stop_worker(t_boot - 60)


def run(warm: bool = True):
    OUT.mkdir(parents=True, exist_ok=True)
    chunks = note_chunks()
    by_section = sections(chunks)
    done = {json.loads(l)["chunk_id"] for l in NOTES.open()} if NOTES.exists() else set()
    todo = [c for c in chunks if c["chunk_id"] not in done]  # file order = book, chapter, section order
    print(f"run: {len(done)} done, {len(todo)} to do", flush=True)
    if not todo:
        return
    spent_before = spent_notes()
    t_boot = time.time()
    boot = P.warm(WORKER) if warm else 0.0
    cl, served = P.client(WORKER), P.E[f"{WORKER.upper()}_MODEL"]
    rate = GPU_USD_PER_H[MODELS[WORKER]["gpu"]] / 3600
    t0, n, errors, stopped = time.perf_counter(), 0, 0, None
    with NOTES.open("a") as f, ThreadPoolExecutor(WORKERS) as pool:
        it = iter(todo)
        futs = {pool.submit(call, cl, served, c, by_section): c
                for c in [next(it) for _ in range(min(WORKERS * 2, len(todo)))]}
        while futs:
            fut = next(as_completed(futs))
            c = futs.pop(fut)
            try:
                f.write(json.dumps(fut.result(), ensure_ascii=False) + "\n")
                f.flush()
                n += 1
            except Exception as e:
                errors += 1
                print(f"   error on {c['chunk_id']}: {e!r}"[:200], flush=True)
            wall = time.perf_counter() - t0
            if n and n % 1000 == 0:
                print(f"   {n}/{len(todo)}  {n / wall:.2f} chunks/s  eta {(len(todo) - n) / (n / wall) / 60:.0f} min  "
                      f"errors {errors}", flush=True)
            if n == GUARD_AFTER and stopped is None:
                projected = spent_before + (boot + wall) * rate + (len(todo) - n) * (wall / n) * rate
                print(f"   cost guard: projected notes total ${projected:.2f} (budget ${NOTES_BUDGET})", flush=True)
                if projected > NOTES_BUDGET:
                    stopped = f"projected ${projected:.2f} > ${NOTES_BUDGET}"
            if stopped is None:
                nxt = next(it, None)
                if nxt is not None:
                    futs[pool.submit(call, cl, served, nxt, by_section)] = nxt
    wall = time.perf_counter() - t0
    stop_worker(t_boot - 3600)
    print(f"run: {n} chunks in {wall / 60:.1f} min, errors {errors}" + (f"; STOPPED: {stopped}" if stopped else ""),
          flush=True)
    save_result("run_" + time.strftime("%Y%m%d-%H%M%S"),
                {**settings(), "chunks_done": n, "errors": errors, "wall_s": round(wall), "cold_start_s": round(boot),
                 "stopped": stopped, "chunks_per_s": round(n / wall, 3)})


def status():
    chunks = note_chunks()
    ids = {c["chunk_id"] for c in chunks}
    recs = [r for r in (json.loads(l) for l in NOTES.open()) if r["chunk_id"] in ids] if NOTES.exists() else []
    print(f"{len(recs)}/{len(chunks)} chunks; notes GPU so far ${spent_notes():.2f}")
    if not recs:
        return
    s = stats(recs)
    print(json.dumps(s, indent=1))
    if len(recs) == len(chunks):
        save_result("full", {**settings(), **s, "gpu_usd_own_log": round(spent_notes(), 3)})
        by_id = {c["chunk_id"]: c for c in chunks}
        sample = random.Random(SEED).sample([r for r in recs if r["note"]], 20)
        with (OUT / "eye_notes.md").open("w") as f:
            f.write(f"# 20 random notes (seed {SEED}) with their chunk, for reading by eye\n\n")
            for i, r in enumerate(sample, 1):
                c = by_id[r["chunk_id"]]
                f.write(f"## {i}. {c['stamp']}  [{c['chunk_id']}, {c['type']}]\n\n**Note:** {r['note']}\n\n"
                        f"<details><summary>chunk</summary>\n\n{P.passage(c)}\n\n</details>\n\n")
        print("eye sample -> data/notes/eye_notes.md")


if __name__ == "__main__":
    {"pilot": pilot, "run": run, "status": status}[sys.argv[1]]()
