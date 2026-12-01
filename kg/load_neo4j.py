"""Phase 8: load the medical graph into Neo4j (local Docker container kg-neo4j, credentials as in RAGS/KG_basics).

All node labels start with `Mbbs`, so the KG_basics demo and the cricket graph in the same database are untouched;
a reload first deletes only Mbbs* nodes.

Structure layer (free, from the chunk payload, all 12,591 chunks):
  (:MbbsBook)-[:CONTAINS]->(:MbbsChapter)-[:CONTAINS]->(:MbbsSection)-[:CONTAINS]->(:MbbsChunk)
  index / front-matter chunks have no chapter: (:MbbsBook)-[:CONTAINS]->(:MbbsChunk)
  (:MbbsChunk)-[:NEXT]->(:MbbsChunk) between neighbouring chunks of one book, in reading order
  Chunk nodes carry ids, type, stamp and pages, not the text (the pipeline reads text from Qdrant by chunk_id).
LLM layer (data/kg/entities.json + triples_verified.jsonl from kg/verify.py apply; falls back to triples.jsonl):
  (:MbbsEntity {key, name, type, types, mentions})
  (:MbbsEntity)-[:<RELATION> {quote, chunk_id, book_id, dose, repaired, verdict, orig_relation, orig_head}]->(:MbbsEntity)
      one edge per kept or fixed triple (verdict kept | fixed), in its corrected direction and relation
  (:MbbsEntity)-[:REJECTED_FACT {orig_relation, reason, quote, chunk_id, book_id}]->(:MbbsEntity)
      rejected triples, original direction; a different type, so fact-relation queries never see them
  (:MbbsEntity)-[:MENTIONED_IN]->(:MbbsChunk)

    docker start kg-neo4j
    uv run kg/load_neo4j.py
"""

import json
import sys
import time
from pathlib import Path

from neo4j import GraphDatabase

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "llm"))
OUT = ROOT / "data" / "kg"
URI, AUTH = "bolt://localhost:7687", ("neo4j", "password123")  # RAGS/KG_basics docker-compose.yml
BATCH = 1000


def batches(rows: list, n: int = BATCH):
    for i in range(0, len(rows), n):
        yield rows[i:i + n]


def main():
    import pilot as P
    from extract import RELATIONS
    t0 = time.perf_counter()
    chunks = P.load_chunks()
    ents = json.loads((OUT / "entities.json").read_text())
    src = OUT / "triples_verified.jsonl" if (OUT / "triples_verified.jsonl").exists() else OUT / "triples.jsonl"
    print(f"0. facts from {src.name}", flush=True)
    triples = [json.loads(l) for l in src.open()]
    drv = GraphDatabase.driver(URI, auth=AUTH)
    with drv.session() as s:
        while True:  # delete only our own nodes, in batches
            n = s.run("MATCH (n) WHERE any(l IN labels(n) WHERE l STARTS WITH 'Mbbs') WITH n LIMIT 20000 "
                      "DETACH DELETE n RETURN count(*) AS c").single()["c"]
            if n == 0:
                break
        for label, key in [("MbbsBook", "book_id"), ("MbbsChapter", "key"), ("MbbsSection", "key"),
                           ("MbbsChunk", "chunk_id"), ("MbbsEntity", "key")]:
            s.run(f"CREATE CONSTRAINT {label.lower()}_{key} IF NOT EXISTS FOR (n:{label}) REQUIRE n.{key} IS UNIQUE")

        books = {c["book_id"]: {"book_id": c["book_id"], "name": c["book"], "subject": c["subject"],
                                "pdf_file": c["pdf_file"]} for c in chunks}
        s.run("UNWIND $rows AS r MERGE (b:MbbsBook {book_id: r.book_id}) SET b += r", rows=list(books.values()))
        chapters, sections, rows = {}, {}, []
        for c in chunks:
            ch = f"{c['book_id']}:{c['chapter_n']}" if c["chapter_n"] is not None else None
            sec = f"{ch}:{' › '.join(c['heading_path'])}" if ch else None
            if ch:
                chapters[ch] = {"key": ch, "book_id": c["book_id"], "chapter_n": c["chapter_n"], "title": c["chapter"]}
                sections[sec] = {"key": sec, "chapter": ch, "heading_path": c["heading_path"],
                                 "title": c["heading_path"][-1] if c["heading_path"] else c["chapter"]}
            rows.append({"chunk_id": c["chunk_id"], "book_id": c["book_id"], "type": c["type"], "stamp": c["stamp"],
                         "chapter_n": c["chapter_n"], "pdf_pages": c["pdf_pages"],
                         "printed_pages": c["printed_pages"], "n_tokens": c["n_tokens"], "section": sec})
        s.run("UNWIND $rows AS r MATCH (b:MbbsBook {book_id: r.book_id}) MERGE (c:MbbsChapter {key: r.key}) "
              "SET c += r MERGE (b)-[:CONTAINS]->(c)", rows=list(chapters.values()))
        for part in batches(list(sections.values())):
            s.run("UNWIND $rows AS r MATCH (c:MbbsChapter {key: r.chapter}) MERGE (s:MbbsSection {key: r.key}) "
                  "SET s.heading_path = r.heading_path, s.title = r.title MERGE (c)-[:CONTAINS]->(s)", rows=part)
        for part in batches(rows):
            s.run("UNWIND $rows AS r MERGE (k:MbbsChunk {chunk_id: r.chunk_id}) "
                  "SET k.book_id = r.book_id, k.type = r.type, k.stamp = r.stamp, k.chapter_n = r.chapter_n, "
                  "k.pdf_pages = r.pdf_pages, k.printed_pages = r.printed_pages, k.n_tokens = r.n_tokens "
                  "WITH k, r CALL (k, r) { "
                  "  WITH k, r WHERE r.section IS NOT NULL MATCH (s:MbbsSection {key: r.section}) "
                  "  MERGE (s)-[:CONTAINS]->(k) } "
                  "WITH k, r CALL (k, r) { "
                  "  WITH k, r WHERE r.section IS NULL MATCH (b:MbbsBook {book_id: r.book_id}) "
                  "  MERGE (b)-[:CONTAINS]->(k) }", rows=part)
        nxt = [{"a": a["chunk_id"], "b": b["chunk_id"]} for a, b in zip(chunks, chunks[1:])
               if a["book_id"] == b["book_id"]]
        for part in batches(nxt):
            s.run("UNWIND $rows AS r MATCH (a:MbbsChunk {chunk_id: r.a}), (b:MbbsChunk {chunk_id: r.b}) "
                  "MERGE (a)-[:NEXT]->(b)", rows=part)
        print(f"1. structure: {len(books)} books, {len(chapters)} chapters, {len(sections)} sections, "
              f"{len(rows)} chunks, {len(nxt)} NEXT ({time.perf_counter() - t0:.0f}s)", flush=True)

        erows = [{"key": e["key"], "name": e["name"], "type": e["type"], "types": json.dumps(e["types"]),
                  "mentions": e["mentions"]} for e in ents.values()]
        for part in batches(erows):
            s.run("UNWIND $rows AS r MERGE (e:MbbsEntity {key: r.key}) SET e += r", rows=part)
        mrows = [{"key": e["key"], "chunk_id": cid} for e in ents.values() for cid in e["chunks"]]
        for part in batches(mrows, 5000):
            s.run("UNWIND $rows AS r MATCH (e:MbbsEntity {key: r.key}), (k:MbbsChunk {chunk_id: r.chunk_id}) "
                  "MERGE (e)-[:MENTIONED_IN]->(k)", rows=part)
        verified = "verdict" in triples[0]
        used = [t for t in triples if t.get("verdict", "kept") != "rejected"]
        for rel in RELATIONS:  # relationship types can't be parameters: one query per relation
            rrows = [t for t in used if t["relation"] == rel]
            for part in batches(rrows):
                s.run(f"UNWIND $rows AS r MATCH (h:MbbsEntity {{key: r.head}}), (t:MbbsEntity {{key: r.tail}}) "
                      f"CREATE (h)-[:{rel} {{quote: r.quote, chunk_id: r.chunk_id, book_id: r.book_id, "
                      f"dose: r.dose, repaired: r.repaired, verdict: coalesce(r.verdict, 'unchecked'), "
                      f"orig_relation: r.orig_relation, orig_head: r.orig_head}}]->(t)", rows=part)
        if verified:  # rejected facts get their own type, so a TREATS/CAUSES/... query can never return them
            rej = [t for t in triples if t["verdict"] == "rejected"]
            for part in batches(rej):
                s.run("UNWIND $rows AS r MATCH (h:MbbsEntity {key: r.orig_head}), (t:MbbsEntity {key: r.orig_tail}) "
                      "CREATE (h)-[:REJECTED_FACT {orig_relation: r.orig_relation, reason: r.reason, quote: r.quote, "
                      "chunk_id: r.chunk_id, book_id: r.book_id}]->(t)", rows=part)
        n_fact = s.run(f"MATCH (:MbbsEntity)-[r]->(:MbbsEntity) WHERE type(r) IN {RELATIONS!r} "
                       "RETURN count(r) AS n").single()["n"]
        n_rej = s.run("MATCH (:MbbsEntity)-[r:REJECTED_FACT]->(:MbbsEntity) RETURN count(r) AS n").single()["n"]
        n_bad = s.run(f"MATCH (:MbbsEntity)-[r]->(:MbbsEntity) WHERE type(r) IN {RELATIONS!r} "
                      "AND NOT r.verdict IN ['kept', 'fixed', 'unchecked'] RETURN count(r) AS n").single()["n"]
        check = {"fact_edges": n_fact, "expected_kept_plus_fixed": len(used), "rejected_edges": n_rej,
                 "expected_rejected": len(triples) - len(used), "fact_edges_with_other_verdict": n_bad,
                 "ok": n_fact == len(used) and n_rej == len(triples) - len(used) and n_bad == 0}
        print(f"   check: {check}", flush=True)
        counts = s.run("MATCH (n) WHERE any(l IN labels(n) WHERE l STARTS WITH 'Mbbs') "
                       "RETURN labels(n)[0] AS label, count(*) AS n ORDER BY label").data()
        rels = s.run("MATCH (a)-[r]->(b) WHERE any(l IN labels(a) WHERE l STARTS WITH 'Mbbs') "
                     "RETURN type(r) AS rel, count(*) AS n ORDER BY n DESC").data()
    drv.close()
    report = {"facts_file": src.name, "check": check,
              "nodes": {c["label"]: c["n"] for c in counts}, "relationships": {r["rel"]: r["n"] for r in rels},
              "load_s": round(time.perf_counter() - t0)}
    (OUT / "neo4j_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "kg"))
    main()
