"""Phase 8, LLM layer: (head, relation, tail) triples from every text and table chunk, each with a source quote.

Worker: Qwen3-14B-FP8 on Modal (llm/modal_llm.py, class Qwen14), non-thinking, temperature 0, JSON schema output.
Prompt v3 = v2 (<= 10 triples) plus the quote fixes:
  - ONE continuous piece of the passage, copied as printed; never "...", never two places joined;
  - usually one whole sentence, at most 40 words;
  - one made-up example of a good and a bad quote.
Code then checks every quote against the passage the model read (whitespace collapsed):
  verbatim        found as is -> kept
  repaired        not found, but one passage sentence matches it closely (SequenceMatcher ratio >= 0.90, or found
                  ignoring case) -> the quote is replaced by that real sentence, triple kept, flagged `repaired`
  rejected        anything else, and every quote containing "..." -> triple dropped (kept in the raw file only)
Schema (his, 2026-11-30): the handoff's 10 entity types + Nutrient, its 10 relations + RISK_FACTOR_FOR.
Index and front-matter chunks (320) are skipped: page lists and abbreviation tables give junk triples.

    uv run kg/extract.py pilot     # the Phase 7 pilot chunks (30 quality + 120 section-ordered) -> rates + projection
    caffeinate -i uv run kg/extract.py run    # all 12,271 chunks, section order, 64 at a time, resumable
    uv run kg/extract.py status

Every answer is appended to data/kg/raw_v3.jsonl as soon as it arrives (chunk id, raw JSON, tokens, finish), so a
crash or a Mac sleep loses nothing and `run` again only does what is missing. Cost guard: after 1,000 chunks of this
run, the projected KG total (GPU $ so far in this phase + the rest at the measured rate) must stay <= KG_BUDGET, else
the run stops by itself.
"""

import difflib
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "llm"))
import pilot as P  # noqa: E402  (also points the OpenAI env at the Qwen servers; no OpenAI key is used)
from modal_llm import GPU_USD_PER_H, MODELS, usage  # noqa: E402

OUT = ROOT / "data" / "kg"
RAW = OUT / "raw_v3.jsonl"
RESULT = ROOT / "results" / "phase8_kg.json"
WORKER = "qwen14"
PROMPT_VERSION = "v3"
MAX_TRIPLES, QUOTE_WORDS, WORKERS, MAX_TOKENS = 10, 40, 64, 2048
REPAIR_RATIO = 0.90
KG_BUDGET = 3.50  # $ for all of Phase 8's LLM work (re-pilot + full run): leaves ~$2 of the $6 hard stop for notes
GUARD_AFTER = 1000
PHASE8_START = "2026-11-30"  # usage records after this count toward KG_BUDGET

ENTITY_TYPES = P.ENTITY_TYPES + ["Nutrient"]
RELATIONS = P.RELATIONS + ["RISK_FACTOR_FOR"]

PROMPT = """Extract medical facts from one textbook passage as (head, relation, tail) triples.

Entity types: {types}
Relations (head -> tail):
  CAUSES (organism/poison/factor causes disease), TREATS (drug/procedure treats disease; put any dose in "dose"),
  PREVENTS (vaccine/drug/measure prevents disease), DIAGNOSED_BY (disease diagnosed by test/sign),
  SYMPTOM_OF (sign/symptom of disease), COMPLICATION_OF (disease is a complication of disease),
  TRANSMITTED_BY (disease transmitted by organism/vector/route), AFFECTS (disease/poison affects anatomy),
  ANTIDOTE_FOR (drug is the antidote for poison), PART_OF (anatomy part of anatomy; programme part of programme),
  RISK_FACTOR_FOR (factor, exposure or habit is a risk factor for disease)

Rules:
- Only facts the passage itself states. No outside knowledge.
- "quote": ONE continuous piece of the passage that states the fact, copied exactly as printed: the same words,
  spelling, numbers and punctuation. Usually one whole sentence (at most {quote_words} words). Never use "..." and
  never join text from two places. If no single piece of the passage states the fact, skip the fact.
- Entity names: short and specific, singular, as the passage names them (expand an abbreviation only if the passage
  does).
- Skip a fact if no relation fits. If the passage states no such fact, return an empty list.
- At most {max_triples} triples, the most important first.

Example (made-up passage): "Measles spreads by droplet infection. Koplik's spots appear before the rash."
  good: {{"head": "Measles", "head_type": "Disease", "relation": "TRANSMITTED_BY", "tail": "droplet infection",
         "tail_type": "Procedure", "quote": "Measles spreads by droplet infection."}}
  bad quote: "Measles spreads ... before the rash." (joins two places)

<passage>
{passage}
</passage>"""


def schema() -> dict:
    triple = {"type": "object", "additionalProperties": False,
              "properties": {"head": {"type": "string"}, "head_type": {"enum": ENTITY_TYPES},
                             "relation": {"enum": RELATIONS}, "tail": {"type": "string"},
                             "tail_type": {"enum": ENTITY_TYPES}, "dose": {"type": "string"},
                             "quote": {"type": "string"}},
              "required": ["head", "head_type", "relation", "tail", "tail_type", "quote"]}
    return {"type": "object", "additionalProperties": False,
            "properties": {"triples": {"type": "array", "items": triple}}, "required": ["triples"]}


def kg_chunks() -> list[dict]:
    return [c for c in P.load_chunks() if c["type"] in ("text", "table")]


# ---------- quote check + repair ----------

SENT = re.compile(r"(?<=[.!?;])\s+|\n+|\s+\|\s+")  # sentence ends, line breaks, table cells "Header: value | ..."


def sentences(text: str) -> list[str]:
    return [s for s in (P.norm(x) for x in SENT.split(text)) if len(s.split()) >= 3]


def check_quote(quote: str, src_norm: str, src_sents: list[str]) -> tuple[str, str | None]:
    """-> (status, quote to keep). status: verbatim | repaired | rejected."""
    q = P.norm(quote)
    if not q or "..." in q or "…" in q:
        return "rejected", None
    if q in src_norm:
        return "verbatim", q
    i = src_norm.lower().find(q.lower())
    if i >= 0:
        return "repaired", src_norm[i:i + len(q)]
    best, ratio = None, 0.0
    for s in src_sents:
        r = difflib.SequenceMatcher(None, q.lower(), s.lower()).ratio()
        if r > ratio:
            best, ratio = s, r
    if ratio >= REPAIR_RATIO:
        return "repaired", best
    return "rejected", None


def parse(c: dict, raw: str) -> tuple[bool, list[dict]]:
    """Schema check + quote check. Returns (json_ok, triples with quote_status; rejected ones included)."""
    try:
        triples = json.loads(raw)["triples"]
        if not all(t["relation"] in RELATIONS and t["head_type"] in ENTITY_TYPES and t["tail_type"] in ENTITY_TYPES
                   for t in triples):
            return False, []
    except Exception:
        return False, []
    src = P.passage(c)
    src_norm, src_sents = P.norm(src), sentences(src)
    for t in triples:
        t["quote_raw"] = t.get("quote", "")
        t["quote_status"], t["quote"] = check_quote(t["quote_raw"], src_norm, src_sents)
    return True, triples


# ---------- LLM calls ----------

def call(cl, served: str, c: dict) -> dict:
    t = time.perf_counter()
    r = cl.chat.completions.create(
        model=served, temperature=0, max_tokens=MAX_TOKENS,
        messages=[{"role": "user", "content": PROMPT.format(types=", ".join(ENTITY_TYPES), passage=P.passage(c),
                                                            quote_words=QUOTE_WORDS, max_triples=MAX_TRIPLES)}],
        response_format={"type": "json_schema", "json_schema": {"name": "triples", "schema": schema()}})
    return {"chunk_id": c["chunk_id"], "raw": r.choices[0].message.content, "finish": r.choices[0].finish_reason,
            "tokens_in": r.usage.prompt_tokens, "tokens_out": r.usage.completion_tokens,
            "s": round(time.perf_counter() - t, 2)}


def stats(chunks: list[dict], recs: list[dict]) -> dict:
    by_id = {c["chunk_id"]: c for c in chunks}
    n_json, trip = 0, []
    for r in recs:
        ok, ts = parse(by_id[r["chunk_id"]], r["raw"])
        n_json += ok
        trip += ts
    st = {s: sum(t["quote_status"] == s for t in trip) for s in ("verbatim", "repaired", "rejected")}
    n = max(len(trip), 1)
    kept = st["verbatim"] + st["repaired"]
    return {"chunks": len(recs), "json_valid": f"{n_json}/{len(recs)}", "triples_raw": len(trip),
            "triples_kept": kept, "kept_per_chunk": round(kept / max(len(recs), 1), 2),
            "quote_verbatim": round(st["verbatim"] / n, 3), "quote_repaired": round(st["repaired"] / n, 3),
            "quote_rejected": round(st["rejected"] / n, 3), "quote_valid_after_repair": round(kept / n, 3),
            "rejected_with_ellipsis": sum(t["quote_status"] == "rejected" and "..." in t["quote_raw"] for t in trip),
            "chunks_with_0_kept": sum(not any(t["quote_status"] != "rejected" for t in parse(by_id[r["chunk_id"]],
                                                                                              r["raw"])[1])
                                      for r in recs),
            "chunks_at_cap": sum(len(parse(by_id[r["chunk_id"]], r["raw"])[1]) >= MAX_TRIPLES for r in recs),
            "finish_length": sum(r["finish"] == "length" for r in recs),
            "tokens_in_per_chunk": round(sum(r["tokens_in"] for r in recs) / max(len(recs), 1)),
            "tokens_out_per_chunk": round(sum(r["tokens_out"] for r in recs) / max(len(recs), 1))}


def settings() -> dict:
    m = MODELS[WORKER]
    return {"model": m["repo"], "revision": m["revision"], "gpu": m["gpu"], "vllm_args": m["args"],
            "temperature": 0, "thinking": False, "prompt_version": PROMPT_VERSION, "max_triples": MAX_TRIPLES,
            "quote_words": QUOTE_WORDS, "max_tokens": MAX_TOKENS, "workers": WORKERS, "repair_ratio": REPAIR_RATIO,
            "entity_types": ENTITY_TYPES, "relations": RELATIONS, "skipped_types": ["index", "extra"]}


def save_result(key: str, value: dict):
    r = json.loads(RESULT.read_text()) if RESULT.exists() else {"phase": 8}
    r[key] = value
    RESULT.parent.mkdir(exist_ok=True)
    RESULT.write_text(json.dumps(r, indent=2))


def phase8_gpu_usd() -> float:
    t0 = time.mktime(time.strptime(PHASE8_START, "%Y-%m-%d"))
    return sum(r["gpu_usd"] for r in usage(t0) if r["model"] == WORKER)


def pilot():
    OUT.mkdir(parents=True, exist_ok=True)
    chunks = kg_chunks()
    by_section = {}
    for c in chunks:
        by_section.setdefault(P.section_key(c), []).append(c)
    quality = P.pick_chunks(chunks)
    throughput = P.pick_throughput(chunks, by_section, {c["chunk_id"] for c in quality})
    print(f"1. pilot v3: quality {len(quality)}, throughput {len(throughput)} chunks", flush=True)
    boot = P.warm(WORKER)
    cl, served = P.client(WORKER), P.E[f"{WORKER.upper()}_MODEL"]
    res = {**settings(), "cold_start_s": round(boot)}
    rows = []
    for name, items in (("quality", quality), ("throughput", throughput)):
        t0 = time.perf_counter()
        with ThreadPoolExecutor(WORKERS) as pool:
            recs = list(pool.map(lambda c: call(cl, served, c), items))
        wall = time.perf_counter() - t0
        res[name] = {**stats(chunks, recs), "out_tok_per_s": round(sum(r["tokens_out"] for r in recs) / wall),
                     **P.projection(wall, len(items), MODELS[WORKER]["gpu"])}
        # projection() scales to all 12,591 chunks; KG runs on 12,271
        res[name]["projected_usd"] = round(res[name]["projected_usd"] * len(chunks) / P.N_TOTAL, 2)
        rows += [{**r, "set": name} for r in recs]
        print(f"2. {name}: {wall:.0f}s wall", flush=True)
    with (OUT / "pilot_v3.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    res["containers"] = [u for u in usage(time.time() - 3600) if u["model"] == WORKER]
    save_result("pilot_v3", res)
    print(json.dumps({k: v for k, v in res.items() if k not in ("containers", "vllm_args", "entity_types",
                                                                  "relations")}, indent=1))


def done_ids() -> set:
    return {json.loads(l)["chunk_id"] for l in RAW.open()} if RAW.exists() else set()


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    chunks = kg_chunks()
    done = done_ids()
    todo = [c for c in chunks if c["chunk_id"] not in done]  # file order = book, chapter, section order
    print(f"1. {len(done)} done, {len(todo)} to do", flush=True)
    if not todo:
        return
    spent_before = phase8_gpu_usd()
    boot = P.warm(WORKER)
    cl, served = P.client(WORKER), P.E[f"{WORKER.upper()}_MODEL"]
    rate = GPU_USD_PER_H[MODELS[WORKER]["gpu"]] / 3600
    t0, n, errors, stopped = time.perf_counter(), 0, 0, None
    with RAW.open("a") as f, ThreadPoolExecutor(WORKERS) as pool:
        it = iter(todo)
        futs = {pool.submit(call, cl, served, c): c for c in [next(it) for _ in range(min(WORKERS * 2, len(todo)))]}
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
            if n and n % 500 == 0:
                left = len(todo) - n
                print(f"   {n}/{len(todo)}  {n / wall:.2f} chunks/s  eta {left / (n / wall) / 60:.0f} min  "
                      f"errors {errors}", flush=True)
            if n == GUARD_AFTER and stopped is None:
                projected = spent_before + (boot + wall) * rate + (len(todo) - n) * (wall / n) * rate
                print(f"   cost guard: projected Phase 8 KG total ${projected:.2f} (budget ${KG_BUDGET})", flush=True)
                if projected > KG_BUDGET:
                    stopped = f"projected ${projected:.2f} > ${KG_BUDGET}"
            if stopped is None:
                nxt = next(it, None)
                if nxt is not None:
                    futs[pool.submit(call, cl, served, nxt)] = nxt
    wall = time.perf_counter() - t0
    print(f"2. {n} chunks in {wall / 60:.1f} min, errors {errors}" + (f"; STOPPED: {stopped}" if stopped else ""),
          flush=True)
    save_result("run_" + time.strftime("%Y%m%d-%H%M%S"),
                {**settings(), "chunks_done": n, "errors": errors, "wall_s": round(wall), "cold_start_s": round(boot),
                 "stopped": stopped, "chunks_per_s": round(n / wall, 3)})


def status():
    chunks = kg_chunks()
    by_id = {c["chunk_id"] for c in chunks}
    recs = [json.loads(l) for l in RAW.open()] if RAW.exists() else []
    recs = [r for r in recs if r["chunk_id"] in by_id]
    print(f"{len(recs)}/{len(chunks)} chunks; Phase 8 GPU so far ${phase8_gpu_usd():.2f}")
    if recs:
        s = stats(chunks, recs)
        print(json.dumps(s, indent=1))
        if len(recs) == len(chunks):
            save_result("full", {**settings(), **s})


if __name__ == "__main__":
    {"pilot": pilot, "run": run, "status": status}[sys.argv[1]]()
