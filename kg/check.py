"""Phase 8 checks on the merged graph files (data/kg/entities.json + triples.jsonl), free.

  counts         triples, entities, per relation, per book, repaired share
  golden         TUNE only: evidence parts whose chunk has >= 1 triple; cross-book (xb) items whose two books' evidence
                 chunks share at least one entity (so a graph walk could link them)
  eye            30 random triples (seed 20261130) -> data/kg/eye_check.md for reading by eye (book text: git-ignored)
  merges         20 random approved bge merges -> data/kg/merge_check.md

    uv run kg/check.py            # all of the above -> data/kg/check.json and results/phase8_kg.json["graph"]
"""

import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "kg"
GOLDEN = ROOT / "data" / "golden"
SEED = 20261130


def main():
    sys.path.insert(0, str(ROOT / "kg"))
    sys.path.insert(0, str(ROOT / "llm"))
    from extract import save_result
    ents = json.loads((OUT / "entities.json").read_text())
    triples = [json.loads(l) for l in (OUT / "triples.jsonl").open()]
    chunk_ents = defaultdict(set)
    for e in ents.values():
        for cid in e["chunks"]:
            chunk_ents[cid].add(e["key"])
    with_triple = {t["chunk_id"] for t in triples}

    counts = {"triples": len(triples), "entities": len(ents),
              "repaired_share": round(sum(t["repaired"] for t in triples) / len(triples), 3),
              "chunks_with_triples": len(with_triple),
              "by_relation": dict(Counter(t["relation"] for t in triples).most_common()),
              "by_book": dict(Counter(t["book_id"] for t in triples).most_common()),
              "entities_by_type": dict(Counter(e["type"] for e in ents.values()).most_common()),
              "entities_in_2plus_books": sum(len({c.split(':')[0] for c in []}) > 1 for e in ents.values())}
    book_of = {}
    for t in triples:
        book_of[t["chunk_id"]] = t["book_id"]
    ent_books = {k: {book_of[c] for c in e["chunks"] if c in book_of} for k, e in ents.items()}
    counts["entities_in_2plus_books"] = sum(len(b) > 1 for b in ent_books.values())

    gmap = json.loads((GOLDEN / "golden_map.json").read_text())
    tune = {k: v for k, v in gmap.items() if v["split"] == "tune"}
    parts = [(k, p) for k, v in tune.items() for p in v["parts"]]
    covered = [(k, p) for k, p in parts if any(c in with_triple for c in p["chunk_ids"])]
    by_cat = defaultdict(lambda: [0, 0])
    for k, p in parts:
        by_cat[k.split("-")[0]][1] += 1
        by_cat[k.split("-")[0]][0] += any(c in with_triple for c in p["chunk_ids"])
    xb = {}
    for k, v in tune.items():
        if not k.startswith("xb-"):
            continue
        sides = [set().union(*(chunk_ents[c] for c in p["chunk_ids"])) for p in v["parts"]]
        shared = set.intersection(*sides) if sides else set()
        xb[k] = {"linked": bool(shared), "n_shared": len(shared)}
    golden = {"tune_evidence_parts": len(parts), "parts_with_triple": len(covered),
              "share": round(len(covered) / len(parts), 3),
              "by_category": {c: f"{a}/{n}" for c, (a, n) in sorted(by_cat.items())},
              "xb_linked": f"{sum(v['linked'] for v in xb.values())}/{len(xb)}", "xb": xb}

    rng = random.Random(SEED)
    sample = rng.sample(triples, 30)
    with (OUT / "eye_check.md").open("w") as f:
        f.write("# 30 random triples (seed 20261130)\n\n")
        for i, t in enumerate(sample, 1):
            f.write(f"{i}. **{t['head']}** —{t['relation']}→ **{t['tail']}**"
                    f"{' (dose: ' + t['dose'] + ')' if t.get('dose') else ''}  [{t['book_id']}, {t['chunk_id']}"
                    f"{', repaired' if t['repaired'] else ''}]\n   > {t['quote']}\n\n")
    approved = []
    with (OUT / "merge_candidates.csv").open() as f:
        approved = [r for r in csv.DictReader(f) if r["approve"].strip().lower() in ("y", "yes")]
    msample = rng.sample(approved, min(20, len(approved)))
    with (OUT / "merge_check.md").open("w") as f:
        f.write("# 20 random approved merges\n\n")
        for r in msample:
            f.write(f"- [{r['type']}] {r['merge']} → {r['keep']} (cos {r['cosine']})\n")

    out = {"counts": counts, "golden": golden, "merges_approved": len(approved)}
    (OUT / "check.json").write_text(json.dumps(out, indent=2))
    save_result("graph", out)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
