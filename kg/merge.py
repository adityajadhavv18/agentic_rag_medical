"""Phase 8: entity merging. Turns the kept triples' head/tail names into graph nodes.

Step 1, by code (always applied):
  - normalise: NFKC, lowercase, dashes/quotes unified, spaces collapsed, outer punctuation stripped
  - plural -> singular ONLY when the singular form is itself an entity name somewhere in the corpus
    ("vaccines" -> "vaccine" if "vaccine" exists; "measles", "rabies", "diabetes" stay as they are)
  - abbreviations -> full names: Park's abbreviation list (front matter) + "Full Name (ABBR)" written anywhere in the
    four books, kept only when the ABBR's letters match the full name's word initials and the ABBR has ONE meaning
    across the corpus (ambiguous ones stay as they are)
  A node's key is its normalised name; its type is its most frequent type (all seen types are kept).
Step 2, by bge similarity (proposed, NOT applied until he approves):
  bge-small cosine >= SIM between node names of the same type; pairs whose numbers differ ("type 1" vs "type 2") or
  where one name has a negation the other lacks are left out. Written to data/kg/merge_candidates.csv with an
  `approve` column for his review; `apply` reads his edited file.

    uv run kg/merge.py propose     # step 1 + candidate list (free, local)
    uv run kg/merge.py apply       # after his review: approved pairs -> data/kg/entities.json + triples.jsonl
"""

import csv
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "kg"))
OUT = ROOT / "data" / "kg"
CANDIDATES = OUT / "merge_candidates.csv"
SIM = 0.93
STOP = {"of", "and", "the", "for", "in", "on", "to", "a", "an", "with", "by", "&"}
NEG = re.compile(r"\b(non|not|no|without|anti|un)\b|^non-|^anti-")


def kept_triples() -> list[dict]:
    import extract as X
    by_id = {c["chunk_id"]: c for c in X.kg_chunks()}
    out = []
    for line in X.RAW.open():
        r = json.loads(line)
        if r["chunk_id"] not in by_id:
            continue
        ok, ts = X.parse(by_id[r["chunk_id"]], r["raw"])
        for t in ts:
            if t["quote_status"] != "rejected" and t["head"].strip() and t["tail"].strip():
                out.append({**t, "chunk_id": r["chunk_id"], "book_id": by_id[r["chunk_id"]]["book_id"]})
    return out


def norm_name(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower()
    s = re.sub(r"[‐-―−]", "-", s).replace("’", "'").replace("‘", "'")
    s = re.sub(r"\s+", " ", s).strip(" .,;:()[]{}\"'")
    return s


def singular(word: str) -> list[str]:
    if len(word) < 4 or word.endswith(("ss", "us", "is")):
        return []
    if word.endswith("ies"):
        return [word[:-3] + "y"]
    if word.endswith(("ches", "shes", "xes", "ses")):
        return [word[:-2], word[:-1]]
    if word.endswith("s"):
        return [word[:-1]]
    return []


def initials_match(abbr: str, full: str) -> bool:
    words = [w for w in re.split(r"[\s\-/]+", full) if w and w.lower() not in STOP]
    letters = re.sub(r"[^a-z0-9]", "", abbr.lower())
    inits = "".join(w[0].lower() for w in words)
    return len(letters) >= 2 and (inits == letters or inits.replace("-", "") == letters)


@cache
def abbreviations() -> dict[str, str]:
    """ABBR (as printed, upper case) -> full name, unambiguous only."""
    import pilot as P
    seen: dict[str, set] = defaultdict(set)
    for c in P.load_chunks():
        body = c["embed_text"].split("\n", 1)[-1]
        if c["type"] == "extra":  # Park's own list, trusted as printed: "ABER Annual blood examination rate"
            for m in re.finditer(r"^([A-Z][A-Z0-9\-/&]{1,9})\s+([A-Z][a-z][^\n]{2,80})$", body, re.M):
                seen[m.group(1)].add(norm_name(m.group(2)))
        for m in re.finditer(r"((?:[A-Za-z][\w\-']*\s+){1,8}?[A-Za-z][\w\-']*)\s+\(([A-Z][A-Za-z0-9\-]{1,9})\)", body):
            words = m.group(1).split()
            abbr = m.group(2)
            n = len(re.sub(r"[^A-Za-z0-9]", "", abbr))
            for k in range(1, min(len(words), n + 3) + 1):  # shortest tail of the phrase whose initials fit
                full = " ".join(words[-k:])
                if initials_match(abbr, full):
                    seen[abbr].add(norm_name(full))
                    break
    return {a: next(iter(f)) for a, f in seen.items() if len(f) == 1}


def code_merge(triples: list[dict]) -> tuple[dict, dict]:
    """-> (surface name -> node key, report counts)."""
    abbr = abbreviations()
    surfaces, stype, ktype = Counter(), defaultdict(Counter), defaultdict(Counter)
    for t in triples:
        for side in ("head", "tail"):
            surfaces[t[side]] += 1
            stype[t[side]][t[f"{side}_type"]] += 1
            ktype[norm_name(t[side])][t[f"{side}_type"]] += 1
    keys = {s: norm_name(s) for s in surfaces}
    present = set(keys.values())
    n_abbr = n_plural = 0
    for s, k in keys.items():
        raw = s.strip()
        full = abbr.get(raw)
        # a known abbreviation merges into its full name only if that name is already an entity OF THE SAME TYPE
        # ("MMR" the Vaccine must not merge into "maternal mortality ratio")
        if full and full != k and full in present and \
                stype[s].most_common(1)[0][0] == ktype[full].most_common(1)[0][0]:
            keys[s] = full
            n_abbr += 1
            continue
        words = k.split(" ")
        for cand in singular(words[-1]):
            sk = " ".join(words[:-1] + [cand])
            if sk in present:
                keys[s] = sk
                n_plural += 1
                break
    report = {"surface_names": len(surfaces), "after_normalise": len(present), "nodes": len(set(keys.values())),
              "abbreviations_known": len(abbr), "abbreviation_merges": n_abbr, "plural_merges": n_plural}
    return keys, report


def nodes_from(triples: list[dict], keys: dict) -> dict:
    nodes = defaultdict(lambda: {"names": Counter(), "types": Counter(), "chunks": set()})
    for t in triples:
        for side in ("head", "tail"):
            n = nodes[keys[t[side]]]
            n["names"][t[side]] += 1
            n["types"][t[f"{side}_type"]] += 1
            n["chunks"].add(t["chunk_id"])
    return nodes


def propose():
    import numpy as np
    from fastembed import TextEmbedding
    triples = kept_triples()
    keys, report = code_merge(triples)
    nodes = nodes_from(triples, keys)
    names = sorted(nodes)
    ntype = {k: nodes[k]["types"].most_common(1)[0][0] for k in names}
    print(f"1. {len(triples)} kept triples -> {report}", flush=True)
    model = TextEmbedding("BAAI/bge-small-en-v1.5")
    vec = np.array(list(model.embed(names, batch_size=64)), dtype=np.float32)
    vec /= np.linalg.norm(vec, axis=1, keepdims=True)
    digits = {k: re.findall(r"\d+", k) for k in names}
    pairs = []
    for i in range(0, len(names), 2048):
        sims = vec[i:i + 2048] @ vec.T
        for a, b in zip(*np.nonzero(sims >= SIM)):
            a += i
            if b <= a or ntype[names[a]] != ntype[names[b]]:
                continue
            x, y = names[a], names[b]
            if digits[x] != digits[y] or bool(NEG.search(x)) != bool(NEG.search(y)):
                continue
            pairs.append((float(sims[a - i, b]), x, y))
    pairs.sort(reverse=True)
    with CANDIDATES.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["approve", "rule", "cosine", "type", "keep", "merge", "keep_mentions", "merge_mentions"])
        for s, x, y in pairs:
            keep, drop = (x, y) if len(nodes[x]["chunks"]) >= len(nodes[y]["chunks"]) else (y, x)
            same = same_words(x, y)
            w.writerow(["y" if same else "n", "same_words" if same else "similar_only", f"{s:.3f}", ntype[x], keep,
                        drop, len(nodes[keep]["chunks"]), len(nodes[drop]["chunks"])])
    report.update({"bge_threshold": SIM, "candidate_pairs": len(pairs),
                   "default_yes_same_words": sum(same_words(x, y) for _, x, y in pairs)})
    (OUT / "merge_report.json").write_text(json.dumps(report, indent=2))
    print(f"2. {len(pairs)} candidate pairs (cosine >= {SIM}, same type), {report['default_yes_same_words']} marked y "
          f"(same words) -> {CANDIDATES.relative_to(ROOT)}")


# bge similarity alone merged subtypes into parents ("primary glaucoma" -> "primary open angle glaucoma") even at
# cosine 0.98, so a pair defaults to "y" only when both names have the SAME WORDS once spelling variants, punctuation,
# small words, plurals, word order and a dangling "(abbr" are ignored. Everything else defaults to "n".
SPELL = [("haem", "hem"), ("oedem", "edem"), ("oesoph", "esoph"), ("aemi", "emi"), ("anaes", "anes"),
         ("paed", "ped"), ("isation", "ization"), ("our", "or"), ("tre", "ter"), ("ae", "e"), ("oe", "e")]


def signature(name: str) -> frozenset:
    s = re.sub(r"\([^)]*\)?$", "", name)  # "toxic shock syndrome (tss" -> "toxic shock syndrome"
    words = []
    for w in re.findall(r"[a-z0-9]+", s.lower()):
        if w in STOP:
            continue
        for a, b in SPELL:
            w = w.replace(a, b)
        sg = singular(w)
        words.append(sg[-1] if sg else w)
    return frozenset(words)


def same_words(x: str, y: str) -> bool:
    sx, sy = signature(x), signature(y)
    return bool(sx) and sx == sy


def relabel():
    """Re-mark an existing candidate file with the same-words rule (no re-embedding)."""
    rows = list(csv.DictReader(CANDIDATES.open()))
    with CANDIDATES.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["approve", "rule", "cosine", "type", "keep", "merge", "keep_mentions", "merge_mentions"])
        for r in rows:
            same = same_words(r["keep"], r["merge"])
            w.writerow(["y" if same else "n", "same_words" if same else "similar_only", r["cosine"], r["type"],
                        r["keep"], r["merge"], r["keep_mentions"], r["merge_mentions"]])
    n = sum(same_words(r["keep"], r["merge"]) for r in rows)
    rep = json.loads((OUT / "merge_report.json").read_text())
    rep["default_yes_same_words"] = n
    (OUT / "merge_report.json").write_text(json.dumps(rep, indent=2))
    print(f"{len(rows)} pairs, {n} marked y (same words), {len(rows) - n} marked n")


def apply():
    triples = kept_triples()
    keys, report = code_merge(triples)
    approved = {}
    with CANDIDATES.open() as f:
        for row in csv.DictReader(f):
            if row["approve"].strip().lower() in ("y", "yes"):
                approved[row["merge"]] = row["keep"]

    def final(k: str) -> str:
        seen = set()
        while k in approved and k not in seen:  # follow chains a -> b -> c
            seen.add(k)
            k = approved[k]
        return k

    keys = {s: final(k) for s, k in keys.items()}
    nodes = nodes_from(triples, keys)
    ents = {k: {"key": k, "name": n["names"].most_common(1)[0][0], "type": n["types"].most_common(1)[0][0],
                "types": dict(n["types"]), "mentions": len(n["chunks"]), "chunks": sorted(n["chunks"])}
            for k, n in nodes.items()}
    (OUT / "entities.json").write_text(json.dumps(ents, ensure_ascii=False))
    with (OUT / "triples.jsonl").open("w") as f:
        for t in triples:
            f.write(json.dumps({"head": keys[t["head"]], "relation": t["relation"], "tail": keys[t["tail"]],
                                "dose": t.get("dose") or None, "quote": t["quote"],
                                "repaired": t["quote_status"] == "repaired", "chunk_id": t["chunk_id"],
                                "book_id": t["book_id"]}, ensure_ascii=False) + "\n")
    report.update({"bge_merges_applied": len(approved), "final_nodes": len(ents), "triples": len(triples)})
    (OUT / "merge_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    {"propose": propose, "relabel": relabel, "apply": apply}[sys.argv[1]]()
