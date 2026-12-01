"""Phase 8b: a second, bigger model checks every KG triple (his choice, 2026-12-01: "go with 32B verify pilot").

Why: 30 triples read by eye gave only 12/30 usable (reversed direction, wrong relation, junk entities). Checking a
given fact is an easier job than extracting it, so the fixed judge model reads each chunk's triples with the passage.

Checker: Qwen3-32B-FP8 on Modal (llm/modal_llm.py, class Qwen = the judge), non-thinking, temperature 0, JSON schema.
Per chunk, one request: the passage + its numbered triples (names, types, relation, quote). Per triple it answers
  rel   the correct relation for the two things, or NONE (= drop)
  swap  true if head and tail must be swapped for that relation
so each triple ends as kept (same rel, no swap) | fixed (other rel and/or swapped) | rejected (NONE).
Nothing is deleted: the verdict is stored next to the triple; the pipeline will use only kept + fixed.
Free code rule before the model: self-loops (head == tail) are rejected without asking.

    uv run kg/verify.py pilot [v1|v2]   # chunks of the 30 eye-check triples + random chunks (~300 triples) + 120
                                        # section-ordered chunks for speed -> verdicts, eye-check files, $ projection

v1 (first pilot): per fact {"n", "rel", "swap"}. The "swap" flag confused the model (it swapped facts that were already
   the right way round and rejected reversed ones instead of swapping) and cost ~26 output tokens per fact.
v2: the two things are shown as A and B with the given fact "A REL B"; the model picks the corrected fact from a fixed
   list ("A REL B" / "B REL A" for each relation, or "NONE"), one short string per fact, in order.

Full run (his choice, 2026-12-01: v2 + type rules, budget raised to a $10 hard stop for KG + notes):
    caffeinate -i uv run kg/verify.py run     # all chunks with triples, 64 at a time, resumable -> data/kg/verify_v2.jsonl
    uv run kg/verify.py apply                 # model verdict + type rules -> data/kg/triples_verified.jsonl
    uv run kg/verify.py eye                   # 50 random final facts (not from the pilots) -> data/kg/verify_eye_full.md
Type rules (free, code): the final fact must fit its relation's head/tail entity types (from the prompt's relation
definitions); if only the swapped fact fits, it is swapped; otherwise it is rejected.
Every triple keeps its original head/relation/tail; verdict = kept | fixed | rejected, with the reason
(model | type-rule | self-loop | model-error). Nothing is deleted.

Outputs: data/kg/verify_pilot[_v2].jsonl (git-ignored), data/kg/verify_eye_old[_v2].md, data/kg/verify_eye_new[_v2].md,
results/phase8_kg.json["verify_pilot[_v2]"] (no book text).
"""

import json
import random
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "llm"))
sys.path.insert(0, str(ROOT / "kg"))
import pilot as P  # noqa: E402
from extract import RELATIONS, save_result  # noqa: E402
from modal_llm import GPU_USD_PER_H, MODELS, usage  # noqa: E402

OUT = ROOT / "data" / "kg"
CHECKER = "qwen"  # Qwen3-32B-FP8, the fixed judge
WORKERS, MAX_TOKENS = 64, 800
SEED = 20261201
PILOT_TRIPLES = 300
EYE_SEED = 20261130  # kg/check.py's sample of 30

PROMPT = """You check facts that another model extracted from a medical textbook passage. Many are wrong. For each
numbered fact, read the passage and the fact's quote and decide what the passage actually says about the two things.

Relations (head -> tail). Direction matters:
  CAUSES           head (organism, poison, factor, disease) causes tail (disease or condition)
  TREATS           head (drug or procedure) treats tail (disease or condition)
  PREVENTS         head (vaccine, drug or measure) prevents tail (disease)
  DIAGNOSED_BY     head (disease) is diagnosed by tail (test or sign)
  SYMPTOM_OF       head (sign or symptom) is a sign/symptom of tail (disease)
  COMPLICATION_OF  head (disease) is a complication of tail (disease)
  TRANSMITTED_BY   head (disease) is transmitted by tail (organism, vector, route)
  AFFECTS          head (disease or poison) damages or involves tail (body part)
  ANTIDOTE_FOR     head (drug) is the antidote for tail (poison)
  PART_OF          head (body part or programme) is a part of tail (body part or programme)
  RISK_FACTOR_FOR  head (factor, exposure, habit) is a risk factor for tail (disease)

For each fact answer:
  "rel":  the correct relation between the two things, or "NONE" to drop the fact
  "swap": true if head and tail must be swapped so the relation reads in the right direction

Rules:
- Keep the given relation (same rel, swap false) when the passage states it in that direction.
- A sign or symptom seen in a disease is SYMPTOM_OF (sign -> disease), never CAUSES or AFFECTS.
- Answer NONE when: the passage does not state a link between the two things; either thing is not a specific medical
  entity (vague words such as "high rate", "organism", "growth", "sex"); head and tail are the same thing; or the link
  is not one of the relations above.
- Judge only from the passage, not outside knowledge.

Examples (made up):
  "Pneumonia DIAGNOSED_BY sputum culture" -> rel DIAGNOSED_BY, swap false
  "Sputum culture DIAGNOSED_BY pneumonia" -> rel DIAGNOSED_BY, swap true
  "Mumps CAUSES parotid swelling" -> rel SYMPTOM_OF, swap true
  "Retina PART_OF photoreceptor" -> rel PART_OF, swap true
  "Poverty AFFECTS growth" -> rel NONE

<passage>
{passage}
</passage>

Facts:
{facts}

Answer every fact, in order, with its number."""


PROMPT_V2 = """You check facts that another model extracted from a medical textbook passage. Many are wrong. Each
fact names two things, A and B, and gives a relation between them. Read the passage and the quote and write the fact
the passage actually states about A and B.

Relations, read left to right:
  X CAUSES Y           X (organism, poison, factor, disease) causes Y (disease or condition)
  X TREATS Y           X (drug or procedure) treats Y (disease or condition)
  X PREVENTS Y         X (vaccine, drug or measure) prevents Y (disease)
  X DIAGNOSED_BY Y     X (disease) is diagnosed by Y (test or sign)
  X SYMPTOM_OF Y       X (sign or symptom) is a sign/symptom of Y (disease)
  X COMPLICATION_OF Y  X (disease) is a complication of Y (disease)
  X TRANSMITTED_BY Y   X (disease) is transmitted by Y (organism, vector, route)
  X AFFECTS Y          X (disease or poison) damages or involves Y (body part)
  X ANTIDOTE_FOR Y     X (drug) is the antidote for Y (poison)
  X PART_OF Y          X (body part or programme) is a part of Y (body part or programme)
  X RISK_FACTOR_FOR Y  X (factor, exposure, habit) is a risk factor for Y (disease)

For each fact answer one string: "A <RELATION> B", "B <RELATION> A", or "NONE".
- If the given fact is right, repeat it unchanged.
- If the two things are linked but the relation or its direction is wrong, write the right one. Put the things in the
  order the relation needs: a test goes after DIAGNOSED_BY, a sign goes before SYMPTOM_OF, the whole goes after PART_OF.
  A reversed fact is fixed by writing it the other way round, not dropped.
- A sign or symptom seen in a disease is "<sign> SYMPTOM_OF <disease>", never CAUSES or AFFECTS.
- "NONE" when: the passage does not state a link between A and B; A or B is not a specific medical entity (vague words
  such as "high rate", "organism", "growth", "sex"); or no relation above fits.
- Judge only from the passage, not outside knowledge.

Examples (made up):
  A = Pneumonia [Disease], B = sputum culture [Test]; given A DIAGNOSED_BY B  -> "A DIAGNOSED_BY B"
  A = sputum culture [Test], B = Pneumonia [Disease]; given A DIAGNOSED_BY B  -> "B DIAGNOSED_BY A"
  A = Mumps [Disease], B = parotid swelling [Sign/Symptom]; given A CAUSES B   -> "B SYMPTOM_OF A"
  A = parotid swelling [Sign/Symptom], B = Mumps [Disease]; given A SYMPTOM_OF B -> "A SYMPTOM_OF B"
  A = Retina [Anatomy], B = photoreceptor [Anatomy]; given A PART_OF B        -> "B PART_OF A"
  A = Poverty [Procedure], B = growth [Sign/Symptom]; given A AFFECTS B       -> "NONE"

<passage>
{passage}
</passage>

Facts:
{facts}

Answer every fact, in order: one string per fact."""

V2_CHOICES = ["NONE"] + [f"{a} {r} {b}" for r in RELATIONS for a, b in (("A", "B"), ("B", "A"))]


def schema_v2(n: int) -> dict:
    return {"type": "object", "additionalProperties": False,
            "properties": {"v": {"type": "array", "items": {"enum": V2_CHOICES}, "minItems": n, "maxItems": n}},
            "required": ["v"]}


def fact_line_v2(k: int, t: dict, ents: dict) -> str:
    h, tl = ents[t["head"]], ents[t["tail"]]
    dose = f' (dose: {t["dose"]})' if t.get("dose") else ""
    return (f'{k}. A = {h["name"]} [{h["type"]}], B = {tl["name"]} [{tl["type"]}]; given A {t["relation"]} B{dose}\n'
            f'   quote: "{t["quote"]}"')


def schema(n: int) -> dict:
    item = {"type": "object", "additionalProperties": False,
            "properties": {"n": {"type": "integer"}, "rel": {"enum": RELATIONS + ["NONE"]}, "swap": {"type": "boolean"}},
            "required": ["n", "rel", "swap"]}
    return {"type": "object", "additionalProperties": False,
            "properties": {"facts": {"type": "array", "items": item, "minItems": n, "maxItems": n}},
            "required": ["facts"]}


def load() -> tuple[dict, dict, dict]:
    ents = json.loads((OUT / "entities.json").read_text())
    triples = [json.loads(l) for l in (OUT / "triples.jsonl").open()]
    for i, t in enumerate(triples):
        t["tid"] = i
    by_chunk = {}
    for t in triples:
        by_chunk.setdefault(t["chunk_id"], []).append(t)
    chunks = {c["chunk_id"]: c for c in P.load_chunks()}
    return ents, by_chunk, chunks


def fact_line(k: int, t: dict, ents: dict) -> str:
    h, tl = ents[t["head"]], ents[t["tail"]]
    dose = f' (dose: {t["dose"]})' if t.get("dose") else ""
    return (f'{k}. {h["name"]} [{h["type"]}] {t["relation"]} {tl["name"]} [{tl["type"]}]{dose}\n'
            f'   quote: "{t["quote"]}"')


def call(cl, served: str, chunk: dict, ts: list[dict], ents: dict, version: str = "v2") -> dict:
    """ts = the chunk's triples that go to the model (self-loops already removed)."""
    t0 = time.perf_counter()
    line, prompt, sch = ((fact_line, PROMPT, schema) if version == "v1" else (fact_line_v2, PROMPT_V2, schema_v2))
    facts = "\n".join(line(k, t, ents) for k, t in enumerate(ts, 1))
    r = cl.chat.completions.create(
        model=served, temperature=0, max_tokens=MAX_TOKENS,
        messages=[{"role": "user", "content": prompt.format(passage=P.passage(chunk), facts=facts)}],
        response_format={"type": "json_schema", "json_schema": {"name": "verdicts", "schema": sch(len(ts))}})
    return {"chunk_id": chunk["chunk_id"], "tids": [t["tid"] for t in ts], "raw": r.choices[0].message.content,
            "finish": r.choices[0].finish_reason, "tokens_in": r.usage.prompt_tokens,
            "tokens_out": r.usage.completion_tokens, "s": round(time.perf_counter() - t0, 2)}


def verdicts(rec: dict, by_tid: dict) -> list[dict]:
    """-> one row per triple: {tid, action: kept|fixed|rejected|error, rel, swap}."""
    try:
        d = json.loads(rec["raw"])
        if "v" in d:  # v2: "A REL B" | "B REL A" | "NONE"
            facts = [{"rel": "NONE", "swap": False} if x == "NONE" else
                     {"rel": x.split()[1], "swap": x.startswith("B ")} for x in d["v"]]
        else:
            facts = d["facts"]
        assert len(facts) == len(rec["tids"])
    except Exception:
        return [{"tid": tid, "action": "error"} for tid in rec["tids"]]
    out = []
    for tid, f in zip(rec["tids"], facts):
        t = by_tid[tid]
        if f["rel"] == "NONE":
            action = "rejected"
        elif f["rel"] == t["relation"] and not f["swap"]:
            action = "kept"
        else:
            action = "fixed"
        out.append({"tid": tid, "action": action, "rel": f["rel"], "swap": f["swap"]})
    return out


def run_set(cl, served, items, ents, version) -> tuple[list[dict], float]:
    t0 = time.perf_counter()
    with ThreadPoolExecutor(WORKERS) as pool:
        recs = list(pool.map(lambda x: call(cl, served, x[0], x[1], ents, version), items))
    return recs, time.perf_counter() - t0


def show(t: dict, v: dict, ents: dict) -> str:
    h, tl = ents[t["head"]]["name"], ents[t["tail"]]["name"]
    if v["action"] == "fixed":
        a, b = (tl, h) if v["swap"] else (h, tl)
        after = f"FIXED → **{a}** —{v['rel']}→ **{b}**"
    else:
        after = v["action"].upper()
    return f"**{h}** —{t['relation']}→ **{tl}**  ⇒  {after}  [{t['book_id']}, {t['chunk_id']}]\n   > {t['quote']}"


def score_old(old: list[dict], vmap: dict, labels: dict) -> dict:
    right, rows = 0, []
    for i, t in enumerate(old, 1):
        v, lab = vmap[t["tid"]], labels[str(i)]
        a = v["action"]
        if lab == "ok":
            ok = a == "kept"
        elif lab == "loose":
            ok = a in ("kept", "rejected")
        elif lab == "drop":
            ok = a == "rejected"
        elif lab == "swap":
            ok = a == "fixed" and v["swap"] and v["rel"] == t["relation"]
        else:  # fix:REL(+swap)
            rel, sw = lab[4:].split("+")[0], lab.endswith("+swap")
            ok = a == "fixed" and v["rel"] == rel and v["swap"] == sw
        right += ok
        rows.append({"item": i, "label": lab, "action": a, "rel": v.get("rel"), "swap": v.get("swap"), "right": ok})
    return {"agree_with_eye": f"{right}/{len(old)}", "rows": rows}


def stop_checker(since: float):
    """Stop our checker container right away instead of paying for the 300 s idle window."""
    for u in usage(since):
        if u["model"] == CHECKER and u["running"]:
            subprocess.run(["modal", "container", "stop", "-y", u["task"]], capture_output=True)
            print(f"   stopped {u['task']}", flush=True)


# ---------- full run (v2) ----------

FULL = OUT / "verify_v2.jsonl"
VERIFIED = OUT / "triples_verified.jsonl"
RUN_BUDGET = 3.50  # $ for this full run (projected 2.60); the cost guard stops it if the projection goes above
GUARD_AFTER = 1000

D, S, Dr, T, Pr, A, O, Va, Po, Pg, N = ("Disease", "Sign/Symptom", "Drug", "Test", "Procedure", "Anatomy", "Organism",
                                        "Vaccine", "Poison", "Programme/Act/Organisation", "Nutrient")
ALL = {D, S, Dr, T, Pr, A, O, Va, Po, Pg, N}
TYPE_RULES = {  # relation: (allowed head types, allowed tail types), from the prompt's definitions
    "CAUSES": (ALL - {A, T, Pg}, {D, S}), "TREATS": ({Dr, Pr, Va, N}, {D, S, Po}),
    "PREVENTS": ({Va, Dr, Pr, N, Pg}, {D, S}), "DIAGNOSED_BY": ({D, Po}, {T, S, Pr}),
    "SYMPTOM_OF": ({S, D}, {D, Po}), "COMPLICATION_OF": ({D, S}, {D, Pr, Dr}),
    "TRANSMITTED_BY": ({D, O}, ALL - {D, T, S}), "AFFECTS": ({D, Po, O, Dr, S}, {A}),
    "ANTIDOTE_FOR": ({Dr}, {Po, Dr}), "PART_OF": (ALL - {D, S}, ALL - {D, S}),
    "RISK_FACTOR_FOR": (ALL - {T}, {D, S})}


def fits(ents: dict, h: str, rel: str, t: str) -> bool:
    hs, ts = TYPE_RULES[rel]
    return ents[h]["type"] in hs and ents[t]["type"] in ts


def final_fact(t: dict, v: dict | None, ents: dict) -> dict:
    """Model verdict + type rules -> the triple with verdict fields (original kept as orig_*)."""
    out = {**{k: t[k] for k in ("head", "relation", "tail", "dose", "quote", "repaired", "chunk_id", "book_id")},
           "orig_head": t["head"], "orig_relation": t["relation"], "orig_tail": t["tail"]}
    if t["head"] == t["tail"]:
        return {**out, "verdict": "rejected", "reason": "self-loop"}
    if v is None or v["action"] == "error":
        return {**out, "verdict": "rejected", "reason": "model-error"}
    if v["action"] == "rejected":
        return {**out, "verdict": "rejected", "reason": "model"}
    h, tl = (t["tail"], t["head"]) if v["swap"] else (t["head"], t["tail"])
    rel = v["rel"]
    if not fits(ents, h, rel, tl):
        if fits(ents, tl, rel, h):
            h, tl = tl, h
        else:
            return {**out, "verdict": "rejected", "reason": "type-rule"}
    same = (h, rel, tl) == (t["head"], t["relation"], t["tail"])
    return {**out, "head": h, "relation": rel, "tail": tl, "verdict": "kept" if same else "fixed",
            "reason": "model" if (v["action"] == "fixed") == (not same) else "model+type-rule"}


def spent_since(day: str) -> float:
    t0 = time.mktime(time.strptime(day, "%Y-%m-%d"))
    return sum(r["gpu_usd"] for r in usage(t0) if r["model"] in ("qwen", "qwen14"))


def run():
    from concurrent.futures import as_completed
    ents, by_chunk, chunks = load()
    done = {json.loads(l)["chunk_id"] for l in FULL.open()} if FULL.exists() else set()
    todo = [(chunks[c], [t for t in ts if t["head"] != t["tail"]]) for c, ts in by_chunk.items() if c not in done]
    todo = [x for x in todo if x[1]]
    print(f"1. {len(done)} chunks done, {len(todo)} to do", flush=True)
    if not todo:
        return
    t_boot = time.time()
    boot = P.warm(CHECKER)
    cl, served = P.client(CHECKER), P.E[f"{CHECKER.upper()}_MODEL"]
    rate = GPU_USD_PER_H[MODELS[CHECKER]["gpu"]] / 3600
    t0, n, errors, stopped = time.perf_counter(), 0, 0, None
    with FULL.open("a") as f, ThreadPoolExecutor(WORKERS) as pool:
        it = iter(todo)
        futs = {pool.submit(call, cl, served, c, ts, ents, "v2"): c
                for c, ts in [next(it) for _ in range(min(WORKERS * 2, len(todo)))]}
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
                print(f"   {n}/{len(todo)}  {n / wall:.2f} chunks/s  eta {(len(todo) - n) / (n / wall) / 60:.0f} min  "
                      f"errors {errors}", flush=True)
            if n == GUARD_AFTER and stopped is None:
                projected = (boot + wall) * rate + (len(todo) - n) * (wall / n) * rate
                print(f"   cost guard: projected run ${projected:.2f} (budget ${RUN_BUDGET})", flush=True)
                if projected > RUN_BUDGET:
                    stopped = f"projected ${projected:.2f} > ${RUN_BUDGET}"
            if stopped is None:
                nxt = next(it, None)
                if nxt is not None:
                    futs[pool.submit(call, cl, served, nxt[0], nxt[1], ents, "v2")] = nxt[0]
    wall = time.perf_counter() - t0
    stop_checker(t_boot - 60)
    print(f"2. {n} chunks in {wall / 60:.1f} min, errors {errors}" + (f"; STOPPED: {stopped}" if stopped else ""),
          flush=True)
    save_result("verify_run_" + time.strftime("%Y%m%d-%H%M%S"),
                {"version": "v2", "checker": MODELS[CHECKER]["repo"], "revision": MODELS[CHECKER]["revision"],
                 "chunks_done": n, "errors": errors, "wall_s": round(wall), "cold_start_s": round(boot),
                 "stopped": stopped, "chunks_per_s": round(n / wall, 3)})


def apply():
    ents, by_chunk, chunks = load()
    by_tid = {t["tid"]: t for ts in by_chunk.values() for t in ts}
    vmap, recs = {}, [json.loads(l) for l in FULL.open()]
    for r in recs:
        for v in verdicts(r, by_tid):
            vmap[v["tid"]] = v
    rows = [final_fact(by_tid[i], vmap.get(i), ents) for i in sorted(by_tid)]
    with VERIFIED.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    c = Counter(r["verdict"] for r in rows)
    out = {"triples": len(rows), "chunks_checked": len(recs), **{k: c.get(k, 0) for k in ("kept", "fixed", "rejected")},
           "share_used": round((c["kept"] + c["fixed"]) / len(rows), 3),
           "reasons": dict(Counter(r["reason"] for r in rows).most_common()),
           "fixed_how": dict(Counter("swap only" if r["relation"] == r["orig_relation"] else
                                     ("relabel+swap" if r["head"] != r["orig_head"] else "relabel")
                                     for r in rows if r["verdict"] == "fixed").most_common()),
           "used_by_relation": dict(Counter(r["relation"] for r in rows if r["verdict"] != "rejected").most_common()),
           "used_by_book": dict(Counter(r["book_id"] for r in rows if r["verdict"] != "rejected").most_common()),
           "finish_length": sum(r["finish"] == "length" for r in recs),
           "tokens_in_per_chunk": round(sum(r["tokens_in"] for r in recs) / len(recs)),
           "tokens_out_per_chunk": round(sum(r["tokens_out"] for r in recs) / len(recs))}
    save_result("verify_full", out)
    print(json.dumps(out, indent=1))


def eye():
    """50 random final facts (kept or fixed), none from the pilot chunks, for reading by eye."""
    ents, _, _ = load()
    rows = [json.loads(l) for l in VERIFIED.open()]
    pilot_chunks = {json.loads(l)["chunk_id"] for f in ("verify_pilot.jsonl", "verify_pilot_v2.jsonl")
                    for l in (OUT / f).open()}
    used = [r for r in rows if r["verdict"] != "rejected" and r["chunk_id"] not in pilot_chunks]
    sample = random.Random(SEED + 2).sample(used, 50)
    rej = [r for r in rows if r["verdict"] == "rejected" and r["reason"] != "self-loop"
           and r["chunk_id"] not in pilot_chunks]
    rsample = random.Random(SEED + 3).sample(rej, 20)
    name = lambda k: ents[k]["name"]
    with (OUT / "verify_eye_full.md").open("w") as f:
        f.write(f"# Full run: 50 random used facts (seed {SEED + 2}), none from pilot chunks\n\n")
        for i, r in enumerate(sample, 1):
            was = "" if r["verdict"] == "kept" else \
                f"  (was: {name(r['orig_head'])} —{r['orig_relation']}→ {name(r['orig_tail'])})"
            f.write(f"{i}. [{r['verdict']}] **{name(r['head'])}** —{r['relation']}→ **{name(r['tail'])}**{was}  "
                    f"[{r['book_id']}, {r['chunk_id']}]\n   > {r['quote']}\n\n")
        f.write(f"\n# 20 random rejected facts (seed {SEED + 3}), to see what is lost\n\n")
        for i, r in enumerate(rsample, 1):
            f.write(f"{i}. [{r['reason']}] **{name(r['orig_head'])}** —{r['orig_relation']}→ **{name(r['orig_tail'])}**"
                    f"  [{r['book_id']}, {r['chunk_id']}]\n   > {r['quote']}\n\n")
    print("written data/kg/verify_eye_full.md")


def pilot(version: str = "v2"):
    sfx = "" if version == "v1" else f"_{version}"
    ents, by_chunk, chunks = load()
    by_tid = {t["tid"]: t for ts in by_chunk.values() for t in ts}
    all_triples = [by_tid[i] for i in sorted(by_tid)]
    old = random.Random(EYE_SEED).sample([{k: v for k, v in t.items() if k != "tid"} for t in all_triples], 30)
    # map the sample back to tids (sample was drawn from the same file order in kg/check.py)
    key = lambda t: (t["chunk_id"], t["head"], t["relation"], t["tail"], t["quote"])
    tid_of = {key(t): t["tid"] for t in all_triples}
    old = [by_tid[tid_of[key(t)]] for t in old]

    rng = random.Random(SEED)
    q_ids = list(dict.fromkeys(t["chunk_id"] for t in old))
    rest = [c for c in by_chunk if c not in set(q_ids)]
    rng.shuffle(rest)
    while sum(len(by_chunk[c]) for c in q_ids) < PILOT_TRIPLES:
        q_ids.append(rest.pop())
    order = list(by_chunk)  # triples.jsonl order = reading order
    start = rng.randrange(len(order) - 200)
    s_ids = [c for c in order[start:] if c not in set(q_ids)][:120]

    def items(ids):
        out, loops = [], []
        for c in ids:
            ts = [t for t in by_chunk[c] if t["head"] != t["tail"]]
            loops += [t for t in by_chunk[c] if t["head"] == t["tail"]]
            if ts:
                out.append((chunks[c], ts))
        return out, loops

    q_items, q_loops = items(q_ids)
    s_items, s_loops = items(s_ids)
    print(f"1. quality {len(q_items)} chunks / {sum(len(x[1]) for x in q_items)} triples (+{len(q_loops)} self-loops); "
          f"speed {len(s_items)} chunks / {sum(len(x[1]) for x in s_items)} triples", flush=True)

    t_boot = time.time()
    boot = P.warm(CHECKER)
    cl, served = P.client(CHECKER), P.E[f"{CHECKER.upper()}_MODEL"]
    q_recs, q_wall = run_set(cl, served, q_items, ents, version)
    print(f"2. quality set {q_wall:.0f}s", flush=True)
    s_recs, s_wall = run_set(cl, served, s_items, ents, version)
    stop_checker(t_boot - 60)
    print(f"3. speed set {s_wall:.0f}s", flush=True)

    with (OUT / f"verify_pilot{sfx}.jsonl").open("w") as f:
        for name, recs in (("quality", q_recs), ("speed", s_recs)):
            for r in recs:
                f.write(json.dumps({**r, "set": name}, ensure_ascii=False) + "\n")

    vmap = {}
    for r in q_recs + s_recs:
        for v in verdicts(r, by_tid):
            vmap[v["tid"]] = v
    for t in q_loops + s_loops:
        vmap[t["tid"]] = {"tid": t["tid"], "action": "rejected", "rel": "NONE", "swap": False, "rule": "self-loop"}

    def summary(recs, loops, wall):
        vs = [vmap[t] for r in recs for t in r["tids"]] + [vmap[t["tid"]] for t in loops]
        c = Counter(v["action"] for v in vs)
        n = len(vs)
        return {"chunks": len(recs), "triples": n, "self_loops": len(loops),
                **{a: c.get(a, 0) for a in ("kept", "fixed", "rejected", "error")},
                "share_kept_or_fixed": round((c["kept"] + c["fixed"]) / n, 3),
                "fixed_swap_only": sum(v["action"] == "fixed" and v["swap"] and v["rel"] == by_tid[v["tid"]]["relation"]
                                       for v in vs),
                "finish_length": sum(r["finish"] == "length" for r in recs),
                "tokens_in_per_chunk": round(sum(r["tokens_in"] for r in recs) / len(recs)),
                "tokens_out_per_chunk": round(sum(r["tokens_out"] for r in recs) / len(recs)),
                "wall_s": round(wall, 1), "s_per_chunk": round(wall / len(recs), 3)}

    q_sum, s_sum = summary(q_recs, q_loops, q_wall), summary(s_recs, s_loops, s_wall)
    n_chunks = sum(1 for c in by_chunk if any(t["head"] != t["tail"] for t in by_chunk[c]))
    rate = GPU_USD_PER_H[MODELS[CHECKER]["gpu"]]
    proj_h = s_sum["s_per_chunk"] * n_chunks / 3600
    projection = {"chunks_to_check": n_chunks, "projected_gpu_h": round(proj_h, 2),
                  "projected_usd_run": round(proj_h * rate, 2),
                  "projected_usd_with_boot": round((proj_h + (boot + 60) / 3600) * rate, 2)}

    labels = json.loads((OUT / "eye_labels_v1.json").read_text())
    old_score = score_old(old, vmap, labels)
    with (OUT / f"verify_eye_old{sfx}.md").open("w") as f:
        f.write("# The 30 old eye-check triples: 32B verdict vs blind label (eye_labels_v1.json)\n\n")
        for i, (t, row) in enumerate(zip(old, old_score["rows"]), 1):
            f.write(f"{i}. [{row['label']} → {'RIGHT' if row['right'] else 'WRONG'}] {show(t, vmap[t['tid']], ents)}\n\n")
    old_tids = {t["tid"] for t in old}
    pool_new = [by_tid[tid] for r in q_recs for tid in r["tids"] if tid not in old_tids]
    new = random.Random(SEED + 1).sample(pool_new, min(50, len(pool_new)))
    with (OUT / f"verify_eye_new{sfx}.md").open("w") as f:
        f.write(f"# 50 new random pilot triples (seed {SEED + 1}) with the 32B verdict, for reading by eye\n\n")
        for i, t in enumerate(new, 1):
            f.write(f"{i}. {show(t, vmap[t['tid']], ents)}\n\n")

    m = MODELS[CHECKER]
    res = {"checker": m["repo"], "revision": m["revision"], "gpu": m["gpu"], "vllm_args": m["args"],
           "temperature": 0, "thinking": False, "version": version, "structured_output": "json_schema (rel enum + NONE, swap bool)" if version == "v1"
           else "json_schema (one enum string per fact: 'A REL B' | 'B REL A' | 'NONE')",
           "workers": WORKERS, "max_tokens": MAX_TOKENS, "seed": SEED, "cold_start_s": round(boot),
           "quality": q_sum, "speed": s_sum, "projection": projection,
           "old_30_vs_blind_eye_labels": old_score["agree_with_eye"],
           "old_30_rows": [{k: v for k, v in r.items()} for r in old_score["rows"]],
           "new_50_eye": "pending (read by eye after the run)",
           "containers": [u for u in usage(t_boot - 60) if u["model"] == CHECKER]}
    time.sleep(15)
    res["containers"] = [u for u in usage(t_boot - 60) if u["model"] == CHECKER]
    save_result(f"verify_pilot{sfx}", res)
    print(json.dumps({k: v for k, v in res.items() if k not in ("vllm_args", "old_30_rows", "containers")}, indent=1))


if __name__ == "__main__":
    {"pilot": pilot, "run": run, "apply": apply, "eye": eye}[sys.argv[1]](*sys.argv[2:])
