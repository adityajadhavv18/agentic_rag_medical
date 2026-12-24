"""Phase 6: index chunks_v1 into Qdrant collection `medical_mbbs_v1` (plain: no contextual notes).

One point per chunk, three named vectors, all built from the chunk's `embed_text` (stamp + plain body):
  dense    BAAI/bge-small-en-v1.5 (384 numbers, cosine)   -> meaning / paraphrase
  bm25     Qdrant/bm25 sparse (term frequencies; Qdrant adds IDF at query time)  -> exact words
  splade   prithivida/Splade_PP_en_v1 sparse (learned term weights + expansion)  -> related words
The payload is every chunk field. `text` (HTML tables kept) is what the LLM reads and what golden evidence matches.

8 GB Mac: FastEmbed batch_size=8, one model in memory at a time, points uploaded from a generator.
Model outputs are cached by sha1(text) in data/qdrant/cache/<model>.pkl as an append-only pickle stream, flushed
every 500 texts, so a crash mid-SPLADE keeps what is done and a re-run embeds nothing it has seen.

Run (Qdrant up: docker start qdrant):
    caffeinate -i uv run ingest/qdrant_ingest.py            # embed (cached) + build collection + checks + snapshot
    uv run ingest/qdrant_ingest.py --no-snapshot
    caffeinate -i uv run ingest/qdrant_ingest.py --notes    # Phase 9: collection `medical_mbbs_notes_v1`

Phase 9 (--notes): same models and settings; the index text is stamp + note + plain body (the note from
data/notes/notes_v1.jsonl goes right after the stamp line of `embed_text`, so it survives bge's 512-token cut).
Chunks without a note (index pages, notes dropped by the number check) keep `embed_text` as is. The payload adds
`note`. `medical_mbbs_v1` is not touched.
"""

import gc
import hashlib
import json
import os
import pickle
import statistics
import sys
import time
import urllib.request
import uuid
from pathlib import Path

from fastembed import SparseTextEmbedding, TextEmbedding
from fastembed.common.utils import remove_non_alphanumeric
from qdrant_client import QdrantClient, models

ROOT = Path(__file__).resolve().parent.parent
CHUNKS = ROOT / "data" / "chunks" / "chunks_v1.jsonl"
OUT = ROOT / "data" / "qdrant"
CACHE = OUT / "cache"

QDRANT_URL = os.environ.get("QDRANT_URL", "http://localhost:6333")  # the server sets it in deploy/.env
COLLECTION = "medical_mbbs_v1"
COLLECTION_NOTES = "medical_mbbs_notes_v1"
NOTES = ROOT / "data" / "notes" / "notes_v1.jsonl"
DENSE_MODEL = "BAAI/bge-small-en-v1.5"
BM25_MODEL = "Qdrant/bm25"
SPLADE_MODEL = "prithivida/Splade_PP_en_v1"
DENSE, BM25, SPLADE = "dense", "bm25", "splade"
BATCH = 8
FLUSH_EVERY = 500


def load_chunks() -> list[dict]:
    return [json.loads(line) for line in CHUNKS.open()]


def notes_texts(chunks: list[dict]) -> tuple[list[str], dict]:
    notes = {}
    for line in NOTES.open():
        r = json.loads(line)
        if r["note"]:
            notes[r["chunk_id"]] = " ".join(r["note"].split())
    texts = []
    for c in chunks:
        n = notes.get(c["chunk_id"])
        stamp, body = c["embed_text"].split("\n", 1)
        texts.append(f"{stamp}\n{n}\n{body}" if n else c["embed_text"])
    return texts, notes


def token_lengths(texts: list[str]) -> dict:
    """bge token counts without truncation: how many index texts are longer than bge's 512 (tail gets cut)."""
    tok = TextEmbedding(DENSE_MODEL).model.tokenizer
    tok.no_truncation()
    tok.no_padding()
    lens = [len(e.ids) for e in tok.encode_batch(texts)]
    return {"max": max(lens), "median": statistics.median(lens), "over_512": sum(l > 512 for l in lens)}


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))  # Qdrant ids must be ints or UUIDs


def text_key(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()


def _read_cache(path: Path) -> dict:
    store = {}
    if not path.exists():
        return store
    with path.open("rb") as f:
        while True:
            pos = f.tell()
            try:
                store.update(pickle.load(f))
            except EOFError:
                break
            except Exception:  # half-written record from a crash: drop it and everything after
                print(f"     cache {path.name}: truncated tail at byte {pos}, dropped", flush=True)
                f.close()
                with path.open("r+b") as g:
                    g.truncate(pos)
                break
    return store


def cached(model: str, texts: list[str], make_embed) -> list:
    """make_embed() -> (texts -> iterator of outputs). Only texts not in the cache are embedded."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{model.replace('/', '_')}.pkl"
    store = _read_cache(path)
    keys = [text_key(t) for t in texts]
    todo = list(dict.fromkeys(i for i, k in enumerate(keys) if k not in store))
    print(f"     {model}: {len(store)} cached, {len(todo)} to embed", flush=True)
    if todo:
        embed = make_embed()
        start, buf = time.perf_counter(), {}
        with path.open("ab") as f:
            for n, (i, out) in enumerate(zip(todo, embed([texts[i] for i in todo])), start=1):
                buf[keys[i]] = out
                if n % FLUSH_EVERY == 0 or n == len(todo):
                    pickle.dump(buf, f)
                    f.flush()
                    store.update(buf)
                    buf = {}
                    rate = n / (time.perf_counter() - start)
                    print(f"     {model}: {n}/{len(todo)}  {rate:.1f} texts/s  "
                          f"eta {(len(todo) - n) / rate / 60:.1f} min", flush=True)
        del embed
        gc.collect()
        print(f"     {model}: embedded {len(todo)} in {time.perf_counter() - start:.0f}s", flush=True)
    return [store[k] for k in keys]


def bm25_avg_words(texts: list[str]) -> float:
    """BM25 length correction is relative to the AVERAGE document length (FastEmbed assumes 256 words); use ours."""
    probe = SparseTextEmbedding(BM25_MODEL).model
    return statistics.mean(len(probe._stem(probe.tokenizer.tokenize(remove_non_alphanumeric(t)))) for t in texts)


def sparse(v) -> models.SparseVector:
    return models.SparseVector(indices=v.indices.tolist(), values=v.values.tolist())


def build_vectors(texts: list[str]) -> dict[str, list]:
    t0 = time.perf_counter()
    dense = cached(DENSE_MODEL, texts,
                   lambda: (lambda ts, m=TextEmbedding(DENSE_MODEL): m.passage_embed(ts, batch_size=BATCH)))
    t1 = time.perf_counter()
    avg = bm25_avg_words(texts)
    bm25 = list(SparseTextEmbedding(BM25_MODEL, avg_len=avg).embed(texts, batch_size=64))  # fast, no cache
    t2 = time.perf_counter()
    splade = cached(SPLADE_MODEL, texts,
                    lambda: (lambda ts, m=SparseTextEmbedding(SPLADE_MODEL): m.embed(ts, batch_size=BATCH)))
    t3 = time.perf_counter()
    print(f"2. vectors ready: dense {t1 - t0:.0f}s, bm25 {t2 - t1:.0f}s (avg_len {avg:.1f} words), "
          f"splade {t3 - t2:.0f}s", flush=True)
    return {DENSE: dense, BM25: bm25, SPLADE: splade, "_timing": {"dense_s": round(t1 - t0), "bm25_s": round(t2 - t1),
                                                                   "splade_s": round(t3 - t2), "bm25_avg_len": avg}}


def create_collection(client: QdrantClient, dim: int) -> None:
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    client.create_collection(
        COLLECTION,
        vectors_config={DENSE: models.VectorParams(size=dim, distance=models.Distance.COSINE)},
        # BM25 vectors hold only the term-frequency half; Modifier.IDF makes Qdrant add word rarity at query time.
        sparse_vectors_config={BM25: models.SparseVectorParams(modifier=models.Modifier.IDF),
                               SPLADE: models.SparseVectorParams()},
    )
    for field, schema in [("book_id", models.PayloadSchemaType.KEYWORD),
                          ("type", models.PayloadSchemaType.KEYWORD),
                          ("chapter_n", models.PayloadSchemaType.INTEGER)]:
        client.create_payload_index(COLLECTION, field_name=field, field_schema=schema, wait=True)


def checks(client: QdrantClient, chunks: list[dict]) -> dict:
    n = client.count(COLLECTION, exact=True).count
    by_book = {}
    for b in ["park_psm", "khurana_ophthal", "dhingra_ent", "bardale_fmt"]:
        flt = models.Filter(must=[models.FieldCondition(key="book_id", match=models.MatchValue(value=b))])
        by_book[b] = client.count(COLLECTION, count_filter=flt, exact=True).count
    expected = {b: sum(c["book_id"] == b for c in chunks) for b in by_book}
    # filtered search: a dense query restricted to Bardale must return only Bardale
    q = next(TextEmbedding(DENSE_MODEL).query_embed("what is the antidote for this poison")).tolist()
    flt = models.Filter(must=[models.FieldCondition(key="book_id", match=models.MatchValue(value="bardale_fmt"))])
    hits = client.query_points(COLLECTION, query=q, using=DENSE, query_filter=flt, limit=20,
                               with_payload=["book_id"]).points
    info = client.get_collection(COLLECTION)
    out = {
        "points": n, "points_ok": n == len(chunks),
        "by_book": by_book, "by_book_ok": by_book == expected,
        "filter_search_only_bardale": all(h.payload["book_id"] == "bardale_fmt" for h in hits) and len(hits) == 20,
        "payload_indexes": sorted(info.payload_schema),
        "status": str(info.status),
    }
    print(f"3. checks: {json.dumps(out)}", flush=True)
    return out


def snapshot(client: QdrantClient) -> dict:
    snap = client.create_snapshot(COLLECTION, wait=True)
    dest = OUT / snap.name
    urllib.request.urlretrieve(f"{QDRANT_URL}/collections/{COLLECTION}/snapshots/{snap.name}", dest)
    print(f"4. snapshot -> {dest.relative_to(ROOT)} ({dest.stat().st_size / 1e6:.0f} MB)", flush=True)
    return {"file": str(dest.relative_to(ROOT)), "bytes": dest.stat().st_size, "checksum": snap.checksum}


def main():
    global COLLECTION
    t_start = time.perf_counter()
    chunks = load_chunks()
    notes = {}
    if "--notes" in sys.argv:
        COLLECTION = COLLECTION_NOTES
        texts, notes = notes_texts(chunks)
        chunks = [{**c, "note": notes.get(c["chunk_id"])} for c in chunks]
    else:
        texts = [c["embed_text"] for c in chunks]
    lengths = token_lengths(texts)
    print(f"1. {len(chunks)} chunks -> '{COLLECTION}' ({len(notes)} with a note); bge tokens {lengths}", flush=True)
    vec = build_vectors(texts)

    client = QdrantClient(url=QDRANT_URL, timeout=300)
    create_collection(client, len(vec[DENSE][0]))
    t_up = time.perf_counter()
    client.upload_points(
        COLLECTION,
        points=(models.PointStruct(
            id=point_id(c["chunk_id"]),
            vector={DENSE: vec[DENSE][i].tolist(), BM25: sparse(vec[BM25][i]), SPLADE: sparse(vec[SPLADE][i])},
            payload=c) for i, c in enumerate(chunks)),
        batch_size=32,
        wait=True,
    )
    upload_s = time.perf_counter() - t_up
    print(f"   uploaded in {upload_s:.0f}s", flush=True)

    report = {"collection": COLLECTION, "chunks_file": str(CHUNKS.relative_to(ROOT)),
              "chunks_sha256": hashlib.sha256(CHUNKS.read_bytes()).hexdigest(),
              "models": {DENSE: DENSE_MODEL, BM25: BM25_MODEL, SPLADE: SPLADE_MODEL}, "batch_size": BATCH,
              "index_text": "stamp + note + plain body" if notes else "embed_text", "chunks_with_note": len(notes),
              "notes_file": str(NOTES.relative_to(ROOT)) if notes else None, "bge_tokens": lengths, "timing_s": {**vec["_timing"], "upload_s": round(upload_s)},
              "checks": checks(client, chunks)}
    if "--no-snapshot" not in sys.argv:
        report["snapshot"] = snapshot(client)
    report["timing_s"]["total_s"] = round(time.perf_counter() - t_start)
    name = "ingest_report_notes.json" if notes else "ingest_report.json"
    (OUT / name).write_text(json.dumps(report, indent=2))
    print(f"done in {report['timing_s']['total_s']}s -> data/qdrant/{name}", flush=True)


if __name__ == "__main__":
    main()
