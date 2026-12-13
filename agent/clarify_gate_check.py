"""Phase 13: should a message be forced to clarification before search? A free check (no LLM, no GPU).

    uv run agent/clarify_gate_check.py

His question (2026-12-13): a stricter gate in front of search. Three candidate signals, measured on the saved
messages: the 81 real TUNE questions (should go to search: any gated one is a wasted question to the student),
the 12 vague ones (should be gated), and the other 28 of the intent set (reported for reference).
  1. short rule      <= 4 words, no question word and no "?"  (code only)
  2. spread          the clarifier's own peek (hybrid top 15): how many chapters / books, and how much of the 15
                     the biggest chapter holds
  3. similarity      the top dense cosine (bge-small) - his first idea, checked too
The short rule won and now lives in agent/graph.py (short_no_question). Results: results/phase13_agent_tune.json["clarify_gate_check"] (ids + numbers).
"""

import json
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "agent"))

import tools as T  # noqa: E402
import graph as G  # noqa: E402
from eval_agent import intent_items, old_items, save  # noqa: E402

B = T.B
short_rule = G.short_no_question  # the same rule the graph uses


def signals(msg: str) -> dict:
    ranked, _ = B.search_all(msg)
    top = ranked["hybrid"][:T.PEEK_K]
    chapters = Counter((h["book_id"], h["chapter"]) for h in top)
    vec = next(B._dense().query_embed(msg)).tolist()
    cos = B._client().query_points(B.COLLECTION, query=vec, using=B.DENSE, limit=1).points[0].score
    return {"short": short_rule(msg), "n_chapters": len(chapters), "n_books": len({b for b, _ in chapters}),
            "top_chapter_share": round(max(chapters.values()) / len(top), 3), "top_cos": round(cos, 4)}


def summary(rows: list[dict], key: str) -> dict:
    xs = [r[key] for r in rows]
    return {"median": round(statistics.median(xs), 3), "min": min(xs), "max": max(xs)}


def main():
    groups = {"real_81": [(it.id, it.question) for it in old_items()]}
    for d in intent_items():
        g = "vague_12" if d["intent"] == "vague" else "other_28"
        groups.setdefault(g, []).append((d["id"], d["question"]))
    rows = {g: [{"id": i, **signals(q)} for i, q in msgs] for g, msgs in groups.items()}

    print("signal            real_81 (want low/none gated)   vague_12 (want all gated)")
    for key in ("n_chapters", "n_books", "top_chapter_share", "top_cos"):
        print(f"{key:18} {summary(rows['real_81'], key)}   {summary(rows['vague_12'], key)}")
    out = {"groups": {g: len(r) for g, r in rows.items()}, "rules": {}}

    def rule(name, f):
        hit = {g: [r["id"] for r in rs if f(r)] for g, rs in rows.items()}
        out["rules"][name] = hit
        print(f"{name:34} gates real {len(hit['real_81']):2}/81 {hit['real_81'][:6]}  vague {len(hit['vague_12']):2}/12  "
              f"other {len(hit['other_28']):2}/28")
    print()
    rule("short (<=4 words, no question)", lambda r: r["short"])
    for n in (6, 8, 10):
        rule(f"spread: chapters >= {n}", lambda r, n=n: r["n_chapters"] >= n)
    for s in (0.2, 0.3, 0.4):
        rule(f"spread: top chapter share <= {s}", lambda r, s=s: r["top_chapter_share"] <= s)
    for c in (0.75, 0.80, 0.85):
        rule(f"similarity: top cos < {c}", lambda r, c=c: r["top_cos"] < c)
    rule("short OR chapters >= 8", lambda r: r["short"] or r["n_chapters"] >= 8)

    out["rows"] = rows
    save("clarify_gate_check", out)


if __name__ == "__main__":
    main()
