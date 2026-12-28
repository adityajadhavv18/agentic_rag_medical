"""Phase 7 pilots on the Modal servers (llm/modal_llm.py), before any full run.

    uv run llm/pilot.py qwen [qwen14 v2]  # 30 chunks: KG triples (draft schema) + contextual notes -> validity, quote
                                  # faithfulness, tokens/s, projected GPU $ for all 12,591 chunks
    uv run llm/pilot.py gptoss    # 5 TUNE questions answered from Phase 6 hybrid top-5 -> answers, latency, $/question
    uv run llm/pilot.py judge     # the eval harness grades those 5 answers with Qwen as judge (wiring check)

Clients: the judge goes through the harness's OpenAI/LangChain clients, so OPENAI_BASE_URL / OPENAI_API_KEY point at
the Qwen server (set below, before eval_harness is imported). The answer calls use their own client on the gpt-oss
server. The live agent's model comes from answer_llm(): gpt-oss on Modal, or OpenAI when .env has ANSWER_PROVIDER=openai
(OPENAI_API_KEY from .env goes only into that one client; the judge stays on Qwen).

Outputs: data/llm/pilot_*.json(l) hold book text (git-ignored); results/phase7_pilot.json holds numbers and settings
only (committable). The TEST split is never touched.
"""

import json
import os
import random
import re
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_env() -> dict:
    return dict(l.split("=", 1) for l in (ROOT / ".env").read_text().splitlines() if "=" in l)


E = _load_env()
os.environ.update({"OPENAI_BASE_URL": E["QWEN_BASE_URL"], "OPENAI_API_BASE": E["QWEN_BASE_URL"],
                   "OPENAI_API_KEY": E["QWEN_API_KEY"], "JUDGE_MODEL": E["QWEN_MODEL"],
                   "LLM_MODEL": E["GPTOSS_MODEL"], "LANGSMITH_TRACING": "false"})

from openai import OpenAI  # noqa: E402

sys.path.insert(0, str(ROOT / "llm"))
sys.path.insert(0, str(ROOT / "ingest"))
from modal_llm import GPU_USD_PER_H, MODELS, usage  # noqa: E402

CHUNKS = ROOT / "data" / "chunks" / "chunks_v1.jsonl"
GOLDEN = ROOT / "data" / "golden"
OUT = ROOT / "data" / "llm"
RESULT = ROOT / "results" / "phase7_pilot.json"
N_TOTAL = 12591
SEED = 20261129
WORKERS = 32
# v1 = the first Qwen3-32B pilot. v2 = the cost trims (2026-11-29, after v1 projected $31.7): fewer and shorter
# triples, and half the section context cut into FIXED windows, so sibling chunks share one prompt prefix that vLLM's
# prefix cache reuses when chunks are sent in section order.
PROMPTS = {"v1": {"max_triples": 15, "quote_words": 40, "section_chars": 12000, "section": "centred", "workers": 32},
           "v2": {"max_triples": 10, "quote_words": 25, "section_chars": 6000, "section": "fixed", "workers": 64}}
N_THROUGHPUT = 120  # v2 also times this many consecutive chunks (whole sections, section order) for the projection

ENTITY_TYPES = ["Disease", "Drug", "Organism", "Anatomy", "Sign/Symptom", "Test", "Procedure", "Vaccine", "Poison",
                "Programme/Act/Organisation"]
RELATIONS = ["CAUSES", "TREATS", "PREVENTS", "DIAGNOSED_BY", "SYMPTOM_OF", "COMPLICATION_OF", "TRANSMITTED_BY",
             "AFFECTS", "ANTIDOTE_FOR", "PART_OF"]

KG_PROMPT = """Extract medical facts from one textbook passage as (head, relation, tail) triples.

Entity types: {types}
Relations (head -> tail):
  CAUSES (organism/poison/factor causes disease), TREATS (drug/procedure treats disease; put any dose in "dose"),
  PREVENTS (vaccine/drug/measure prevents disease), DIAGNOSED_BY (disease diagnosed by test/sign),
  SYMPTOM_OF (sign/symptom of disease), COMPLICATION_OF (disease is a complication of disease),
  TRANSMITTED_BY (disease transmitted by organism/vector/route), AFFECTS (disease/poison affects anatomy),
  ANTIDOTE_FOR (drug is the antidote for poison), PART_OF (anatomy part of anatomy; programme part of programme)

Rules:
- Only facts the passage itself states. No outside knowledge.
- "quote": copy the shortest span of the passage that states the fact, character for character (at most {quote_words}
  words).
- Entity names: short and specific, singular, as the passage names them (expand an abbreviation only if the passage
  does).
- Skip a fact if no relation fits. If the passage states no such fact, return an empty list.
- At most {max_triples} triples, the most important first.

<passage>
{passage}
</passage>"""

NOTE_PROMPT = """<label>
{label}
</label>
<section>
{section}
</section>
<chunk>
{chunk}
</chunk>
The search index already labels this chunk with the label above: the book, chapter and heading path. Write a note
(1-2 sentences, under 60 words) that tells THIS chunk apart from the other chunks of the same section:
- Start with the topic itself. Never start with "This chunk" or "This section".
- Cover the chunk from its first sentence to its last.
- Name the specific diseases, drugs, organisms, tests, signs, numbers and doses it gives.
- Replace "it", "this disease", "the drug" with the names they stand for, using the section.
- For a table: what it lists (its rows and columns).
- Use only facts in the section and the chunk. Never add outside facts or mention other books.
- Don't repeat the label.
Answer only with the note."""

ANSWER_SYSTEM = """You are a study assistant for an MBBS student. Answer the question using ONLY the numbered textbook
passages. After each sentence, cite the passage(s) it comes from, like [1] or [2][3]. Be concise and exact: keep the
book's numbers, doses and terms. If the passages do not contain the answer, reply starting with exactly:
"I don't know based on the provided books." """


def kg_schema() -> dict:
    triple = {"type": "object", "additionalProperties": False,
              "properties": {"head": {"type": "string"}, "head_type": {"enum": ENTITY_TYPES},
                             "relation": {"enum": RELATIONS}, "tail": {"type": "string"},
                             "tail_type": {"enum": ENTITY_TYPES}, "dose": {"type": "string"},
                             "quote": {"type": "string"}},
              "required": ["head", "head_type", "relation", "tail", "tail_type", "quote"]}
    return {"type": "object", "additionalProperties": False,
            "properties": {"triples": {"type": "array", "items": triple}}, "required": ["triples"]}


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def load_chunks() -> list[dict]:
    return [json.loads(l) for l in CHUNKS.open()]


def passage(c: dict) -> str:
    """What the LLM reads: text chunks as is; tables as their plain 'Header: value |' body (quotable, no HTML)."""
    return c["embed_text"].split("\n", 1)[1] if c["type"] == "table" else c["text"]


def section_key(c: dict) -> tuple:
    return c["book_id"], c["chapter_n"], tuple(c["heading_path"])


def section_text(c: dict, by_section: dict, p: dict) -> str:
    group = by_section[section_key(c)]
    i = next(k for k, g in enumerate(group) if g["chunk_id"] == c["chunk_id"])
    if p["section"] == "fixed":  # cut the section into consecutive windows of <= section_chars; use the chunk's own
        windows, cur, size = [], [], 0
        for g in group:
            if cur and size + len(passage(g)) > p["section_chars"]:
                windows.append(cur)
                cur, size = [], 0
            cur.append(g)
            size += len(passage(g))
        windows.append(cur)
        win = next(w for w in windows if any(g["chunk_id"] == c["chunk_id"] for g in w))
        return "\n\n".join(passage(g) for g in win)
    SECTION_CHARS = p["section_chars"]
    lo, hi, size = i, i + 1, len(passage(c))
    while (lo > 0 or hi < len(group)) and size < SECTION_CHARS:  # grow outwards, nearest neighbours first
        if lo > 0:
            lo -= 1
            size += len(passage(group[lo]))
        if hi < len(group) and size < SECTION_CHARS:
            size += len(passage(group[hi]))
            hi += 1
    return "\n\n".join(passage(g) for g in group[lo:hi])


def pick_chunks(chunks: list[dict]) -> list[dict]:
    """30 chunks, seeded: 6 text chunks (>=100 tokens) per book + 6 tables (Park's 2, Khurana 1, Dhingra 1, Bardale 2)."""
    rng = random.Random(SEED)
    plan = {"park_psm": (6, 2), "khurana_ophthal": (6, 1), "dhingra_ent": (6, 1), "bardale_fmt": (6, 2)}
    picks = []
    for book, (n_text, n_table) in plan.items():
        text = [c for c in chunks if c["book_id"] == book and c["type"] == "text" and c["n_tokens"] >= 100]
        table = [c for c in chunks if c["book_id"] == book and c["type"] == "table" and c["n_tokens"] >= 60]
        picks += rng.sample(text, n_text) + rng.sample(table, n_table)
    return picks


def client(name: str) -> OpenAI:
    return OpenAI(base_url=E[f"{name.upper()}_BASE_URL"], api_key=E[MODELS[name]["key_env"]], timeout=900,
                  max_retries=0)


OPENAI_MODEL = E.get("OPENAI_MODEL", "gpt-4o-mini")


def answer_provider() -> str:
    """Who runs the agent's own LLM calls: "gptoss" (Modal, the default) or "openai"."""
    p = E.get("ANSWER_PROVIDER", "gptoss").strip().lower()
    if p not in ("gptoss", "openai"):
        raise ValueError(f"ANSWER_PROVIDER must be gptoss or openai, not {p!r}")
    return p


class _OpenAIChat:
    """The OpenAI client behind the same cl.chat.completions.create(...) the agent already calls. Two differences
    from vLLM + gpt-oss: gpt-4o-mini rejects reasoning_effort, and a JSON schema is only enforced with strict=True."""

    def __init__(self):
        self._cl = OpenAI(base_url="https://api.openai.com/v1", api_key=E["OPENAI_API_KEY"], timeout=120, max_retries=6)
        self.chat = self.completions = self

    def create(self, **kw):
        kw.pop("reasoning_effort", None)
        rf = kw.get("response_format")
        if rf and rf.get("type") == "json_schema":
            kw["response_format"] = {**rf, "json_schema": {**rf["json_schema"], "strict": True}}
        return self._cl.chat.completions.create(**kw)


def answer_llm() -> tuple:
    """(client, model) for every LLM call the live agent makes: router, rerank, answer, CRAG, clarify, merge."""
    if answer_provider() == "openai":
        return _OpenAIChat(), OPENAI_MODEL
    return client("gptoss"), E["GPTOSS_MODEL"]


def warm(name: str) -> float:
    """Wake the server (cold start = GPU boot + model load) and return the seconds it took."""
    cl, t0 = client(name), time.perf_counter()
    while True:
        try:
            cl.models.list()
            s = time.perf_counter() - t0
            print(f"   {name} ready after {s:.0f}s", flush=True)
            return s
        except Exception as e:
            if time.perf_counter() - t0 > 1800:
                raise RuntimeError(f"{name} not ready after 30 min: {e}")
            time.sleep(10)


def run_parallel(fn, items, workers: int = WORKERS):
    t0 = time.perf_counter()
    with ThreadPoolExecutor(workers) as pool:  # map submits in order, so section-ordered input stays ordered
        out = list(pool.map(fn, items))
    return out, time.perf_counter() - t0


def projection(wall_s: float, n: int, gpu: str) -> dict:
    per_chunk = wall_s / n
    gpu_s = per_chunk * N_TOTAL
    return {"wall_s": round(wall_s, 1), "s_per_chunk": round(per_chunk, 3), "projected_gpu_h": round(gpu_s / 3600, 2),
            "projected_usd": round(gpu_s / 3600 * GPU_USD_PER_H[gpu], 2)}


def _result() -> dict:
    return json.loads(RESULT.read_text()) if RESULT.exists() else {"phase": 7}


def _save_result(key: str, value: dict):
    r = _result()
    r[key] = value
    RESULT.parent.mkdir(exist_ok=True)
    RESULT.write_text(json.dumps(r, indent=2))


def pick_throughput(chunks: list[dict], by_section: dict, exclude: set) -> list[dict]:
    """~N_THROUGHPUT consecutive chunks: seeded random sections with >= 2 chunks, all their chunks, section order.
    This is how a full run sends work (section by section), so the timing includes prefix-cache reuse."""
    rng = random.Random(SEED + 1)
    keys = [k for k, g in by_section.items() if len(g) >= 2 and not any(c["chunk_id"] in exclude for c in g)]
    rng.shuffle(keys)
    out = []
    for k in keys:
        if len(out) >= N_THROUGHPUT:
            break
        out += by_section[k]
    return out


def score_kg(c: dict, raw: str) -> tuple[bool, list[dict]]:
    try:
        triples = json.loads(raw)["triples"]
        ok = all(t["relation"] in RELATIONS and t["head_type"] in ENTITY_TYPES and t["tail_type"] in ENTITY_TYPES
                 for t in triples)
    except Exception:
        return False, []
    src = norm(passage(c))
    for t in triples:
        t["quote_ok"] = norm(t.get("quote", "")) in src
        t["quote_ok_ci"] = norm(t.get("quote", "")).lower() in src.lower()
    return ok, triples


def kg_stats(rows: list[dict], wall: float, gpu: str, p: dict) -> dict:
    trip = [t for r in rows for t in r["triples"]]
    out_tok = sum(r["kg_out"] for r in rows)
    return {"chunks": len(rows), "json_valid": f"{sum(r['json_ok'] for r in rows)}/{len(rows)}", "triples": len(trip),
            "triples_per_chunk": round(len(trip) / len(rows), 2),
            "chunks_with_0_triples": sum(not r["triples"] for r in rows),
            "chunks_at_cap": sum(len(r["triples"]) >= p["max_triples"] for r in rows),
            "quote_verbatim": round(sum(t["quote_ok"] for t in trip) / max(len(trip), 1), 3),
            "quote_verbatim_ignoring_case": round(sum(t["quote_ok_ci"] for t in trip) / max(len(trip), 1), 3),
            "finish_length": sum(r["kg_finish"] == "length" for r in rows),
            "tokens_in_per_chunk": round(statistics.mean(r["kg_in"] for r in rows)),
            "tokens_out_per_chunk": round(out_tok / len(rows)), "out_tok_per_s_aggregate": round(out_tok / wall),
            **projection(wall, len(rows), gpu)}


def note_stats(rows: list[dict], wall: float, gpu: str) -> dict:
    out_tok = sum(r["note_out"] for r in rows)
    return {"chunks": len(rows), "tokens_in_per_chunk": round(statistics.mean(r["note_in"] for r in rows)),
            "tokens_out_per_chunk": round(out_tok / len(rows)),
            "words_median": statistics.median(r["note_words"] for r in rows),
            "words_max": max(r["note_words"] for r in rows),
            "starts_with_this_chunk": sum(r["note_starts_this"] for r in rows),
            "out_tok_per_s_aggregate": round(out_tok / wall), **projection(wall, len(rows), gpu)}


def pilot_qwen(name: str = "qwen", version: str = "v1"):
    OUT.mkdir(parents=True, exist_ok=True)
    m, p, since = MODELS[name], PROMPTS[version], time.time()
    chunks = load_chunks()
    by_section = {}
    for c in chunks:
        by_section.setdefault(section_key(c), []).append(c)
    picks = pick_chunks(chunks)
    sets = {"quality": picks}
    if version != "v1":
        sets["throughput"] = pick_throughput(chunks, by_section, {c["chunk_id"] for c in picks})
    print(f"1. {name} {version}: " + ", ".join(f"{k} {len(v)} chunks" for k, v in sets.items()), flush=True)
    boot_s = warm(name)
    cl, served = client(name), E[f"{name.upper()}_MODEL"]

    def kg(c):
        t = time.perf_counter()
        r = cl.chat.completions.create(
            model=served, temperature=0, max_tokens=2048,
            messages=[{"role": "user", "content": KG_PROMPT.format(
                types=", ".join(ENTITY_TYPES), passage=passage(c), quote_words=p["quote_words"],
                max_triples=p["max_triples"])}],
            response_format={"type": "json_schema", "json_schema": {"name": "triples", "schema": kg_schema()}})
        return c, r, time.perf_counter() - t

    def note(c):
        t = time.perf_counter()
        r = cl.chat.completions.create(
            model=served, temperature=0, max_tokens=160,
            messages=[{"role": "user", "content": NOTE_PROMPT.format(
                label=c["stamp"], section=section_text(c, by_section, p), chunk=passage(c))}])
        return c, r, time.perf_counter() - t

    res = {"model": m["repo"], "revision": m["revision"], "served": served, "gpu": m["gpu"], "vllm_args": m["args"],
           "temperature": 0, "thinking": False, "seed": SEED, "prompt_version": version, "prompt_limits": p,
           "kg_max_tokens": 2048, "note_max_tokens": 160,
           "structured_output": "json_schema (entity/relation enums)", "cold_start_s": round(boot_s)}
    all_rows = []
    for set_name, items in sets.items():
        kg_out, kg_wall = run_parallel(kg, items, p["workers"])
        note_out, note_wall = run_parallel(note, items, p["workers"])
        print(f"2. {set_name}: triples {kg_wall:.0f}s, notes {note_wall:.0f}s wall", flush=True)
        rows = []
        for (c, r, s), (_, rn, sn) in zip(kg_out, note_out):
            ok, triples = score_kg(c, r.choices[0].message.content)
            note_text = rn.choices[0].message.content.strip()
            rows.append({"set": set_name, "chunk_id": c["chunk_id"], "book_id": c["book_id"], "type": c["type"],
                         "json_ok": ok, "triples": triples, "kg_in": r.usage.prompt_tokens,
                         "kg_out": r.usage.completion_tokens, "kg_s": round(s, 1),
                         "kg_finish": r.choices[0].finish_reason, "note": note_text,
                         "note_words": len(note_text.split()), "note_in": rn.usage.prompt_tokens,
                         "note_out": rn.usage.completion_tokens, "note_s": round(sn, 1),
                         "note_starts_this": bool(re.match(r"(?i)this (chunk|section|passage|table)", note_text))})
        res[set_name] = {"kg": kg_stats(rows, kg_wall, m["gpu"], p), "notes": note_stats(rows, note_wall, m["gpu"])}
        all_rows += rows
    tag = "" if (name, version) == ("qwen", "v1") else f"_{name}_{version}"
    with (OUT / f"pilot_qwen{tag}.jsonl").open("w") as f:
        for row in all_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    proj = res.get("throughput", res["quality"])  # steady-state, section-ordered timing when we have it
    res["projection_from"] = "throughput" if "throughput" in res else "quality"
    res["projected_kg_plus_notes_usd"] = round(proj["kg"]["projected_usd"] + proj["notes"]["projected_usd"], 2)
    res["containers"] = usage(since - 60)
    _save_result(f"{name}_{version}_pilot" if tag else "qwen_pilot", res)
    print(json.dumps({k: v for k, v in res.items() if k != "containers"}, indent=1))


def pick_questions():
    from eval_harness import load_golden
    items = load_golden(str(GOLDEN / "golden_mbbs_tune_v1.jsonl"))
    rng = random.Random(SEED)
    return [rng.choice([it for it in items if it.id.startswith(cat + "-")]) for cat in ["sim", "tab", "mp", "xb", "na"]]


def pilot_gptoss():
    from baseline_retrieval import search_all
    OUT.mkdir(parents=True, exist_ok=True)
    m, since = MODELS["gptoss"], time.time()
    by_id = {c["chunk_id"]: c for c in load_chunks()}
    qs = pick_questions()
    print(f"1. questions: {[q.id for q in qs]}", flush=True)
    boot_s = warm("gptoss")
    cl = client("gptoss")
    rows = []
    for q in qs:  # one at a time, like a student using the app
        hits = search_all(q.question)[0]["hybrid"][:5]
        ctx = [by_id[h["chunk_id"]] for h in hits]
        blocks = "\n\n".join(f"[{i}] {c['stamp']} (p. {c['printed_pages'][0]})\n{c['text']}"
                             for i, c in enumerate(ctx, start=1))
        t = time.perf_counter()
        r = cl.chat.completions.create(
            model=E["GPTOSS_MODEL"], temperature=0, max_tokens=2048, reasoning_effort="low",
            messages=[{"role": "system", "content": ANSWER_SYSTEM},
                      {"role": "user", "content": f"{blocks}\n\nQuestion: {q.question}"}])
        s = time.perf_counter() - t
        msg = r.choices[0].message
        rows.append({"id": q.id, "question": q.question, "answer": (msg.content or "").strip(),
                     "reasoning_chars": len(getattr(msg, "reasoning_content", None) or ""),
                     "finish": r.choices[0].finish_reason, "latency_s": round(s, 2),
                     "tokens_in": r.usage.prompt_tokens, "tokens_out": r.usage.completion_tokens,
                     "context_ids": [c["chunk_id"] for c in ctx], "contexts": [c["text"] for c in ctx],
                     "context_books": [c["book_id"] for c in ctx]})
        print(f"   {q.id}: {s:.1f}s, {r.usage.completion_tokens} out tokens, finish={r.choices[0].finish_reason}",
              flush=True)
    (OUT / "pilot_gptoss.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    lat = [r["latency_s"] for r in rows]
    res = {"model": m["repo"], "revision": m["revision"], "served": E["GPTOSS_MODEL"], "gpu": m["gpu"],
           "vllm_args": m["args"], "temperature": 0, "reasoning_effort": "low", "seed": SEED,
           "questions": [r["id"] for r in rows], "contexts": "Phase 6 hybrid RRF top 5, chunk text",
           "cold_start_s": round(boot_s), "latency_s_median": statistics.median(lat), "latency_s_max": max(lat),
           "tokens_in_mean": round(statistics.mean(r["tokens_in"] for r in rows)),
           "tokens_out_mean": round(statistics.mean(r["tokens_out"] for r in rows)),
           "finish_length": sum(r["finish"] == "length" for r in rows),
           "usd_per_question_marginal": round(statistics.mean(lat) / 3600 * GPU_USD_PER_H[m["gpu"]], 5),
           "containers": usage(since - 60)}
    _save_result("gptoss_pilot", res)
    print(json.dumps({k: v for k, v in res.items() if k != "containers"}, indent=1))


def pilot_judge():
    from eval_harness import load_golden
    from eval_harness.metrics import score_run
    from eval_harness.schema import PipelineOutput, QuestionResult
    rows = json.loads((OUT / "pilot_gptoss.json").read_text())
    golden = {g.id: g for g in load_golden(str(GOLDEN / "golden_mbbs_tune_v1.jsonl"))}
    items = [golden[r["id"]] for r in rows]
    results = [QuestionResult(golden_id=r["id"], latency_ms=r["latency_s"] * 1000,
                              output=PipelineOutput(answer=r["answer"], contexts=r["contexts"],
                                                    context_ids=r["context_books"], tokens_in=r["tokens_in"],
                                                    tokens_out=r["tokens_out"]))
               for r in rows]
    since = time.time()
    boot_s = warm("qwen")
    t = time.perf_counter()
    summary = score_run(items, results, use_llm_judge=True)
    judge_s = time.perf_counter() - t
    per_q = {r.golden_id: r.scores for r in results}
    expected = {"faithfulness", "answer_relevancy", "context_precision", "context_recall"}
    missing = {gid: sorted(expected - set(s)) for gid, s in per_q.items()
               if golden[gid].question_type != "no_answer" and not s.get("refused") and expected - set(s)}
    (OUT / "pilot_judge.json").write_text(json.dumps({"summary": summary, "per_question": per_q}, indent=1))
    res = {"judge": MODELS["qwen"]["repo"], "judge_revision": MODELS["qwen"]["revision"],
           "answer_model": MODELS["gptoss"]["repo"], "cold_start_s": round(boot_s), "judge_wall_s": round(judge_s),
           "metrics_missing": missing, "summary": summary, "per_question": per_q,
           "judge_cost_usd_in_summary": "judge_cost_usd" in summary, "containers": usage(since - 60)}
    _save_result("judge_check", res)
    print(json.dumps({k: v for k, v in res.items() if k != "containers"}, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "qwen":
        pilot_qwen(*sys.argv[2:4])  # [model] [prompt version], default qwen v1
    else:
        {"gptoss": pilot_gptoss, "judge": pilot_judge}[sys.argv[1]]()
