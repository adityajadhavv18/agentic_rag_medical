# Phase 6: Qdrant ingestion (plain) + retrieval baseline

**Goal:** put all 12,591 chunks into a local Qdrant collection, then measure how well plain search finds the golden evidence on the TUNE split. Every later step (contextual notes, KG, the agent pipeline) is compared against this number.

**Choices** (his, 2026-11-28, "go with your recommendations"):
- hybrid = RRF of all three lists only (no extra dense+BM25 row);
- one extra number for cross-book (xb) items: both evidence books in the top 20;
- 10 sanity questions written by me, with book and chapter fixed before any search ran.

Scripts: `ingest/qdrant_ingest.py`, `ingest/baseline_retrieval.py`, `ingest/sanity_questions.json`. $0, local (MacBook M1, 8 GB).

## Collection `medical_mbbs_v1`

| | |
|---|---|
| Store | Qdrant v1.19.0, local Docker container `qdrant` |
| Points | one per chunk, id = uuid5(chunk_id) |
| Index text | `embed_text` (stamp + plain body) only |
| `dense` | `BAAI/bge-small-en-v1.5`, 384 dims, cosine |
| `bm25` | `Qdrant/bm25` sparse, `Modifier.IDF` (Qdrant adds word rarity at query time), avg_len = 116.1 words (measured on our texts, FastEmbed default 256) |
| `splade` | `prithivida/Splade_PP_en_v1` sparse |
| Payload | every chunk field (incl. `text`, which the LLM reads and evidence is matched against) |
| Payload indexes | `book_id` (keyword), `type` (keyword), `chapter_n` (integer) |
| Libraries | fastembed 0.9.1, qdrant-client 1.20.0 |

**Run** (`caffeinate -i`, FastEmbed batch 8, points from a generator, one model loaded at a time):

| Step | Time |
|---|---:|
| dense | 1,099 s (~11.6 texts/s) |
| bm25 | 6 s |
| splade | 5,723 s (~2.2 texts/s) |
| upload | 8 s |
| **total incl. snapshot** | **6,847 s (1 h 54 min)** |

SPLADE took ~95 min, longer than the 30–60 min estimate. Embeddings are cached by sha1(embed_text) in `data/qdrant/cache/` (dense 19 MB, SPLADE 39 MB), written every 500 texts as an append-only pickle stream, so a crash keeps finished work and a re-run embeds nothing it has seen.

## Checks (all passed)

1. **Count:** 12,591 points = chunk count. Per book: Park's 6,600, Khurana 2,321, Dhingra 1,805, Bardale 1,865 (same as `chunks_v1`).
2. **Filter:** a dense search restricted to `book_id = bardale_fmt` returned 20 of 20 Bardale chunks. Collection status green, 3 payload indexes present.
3. **Sanity questions** (10, 2–3 per book; pass = expected book + chapter in the top 5):

| dense | bm25 | splade | hybrid |
|---:|---:|---:|---:|
| 10/10 | 9/10 | 10/10 | **10/10** |

   BM25's one miss: the organophosphate antidote question landed in Bardale's general toxicology chapter, not the pesticides chapter. Hybrid's top 1 was the expected chapter in 9/10.

4. **Snapshot:** `data/qdrant/medical_mbbs_v1-8030681723779310-2026-11-28-08-18-44.snapshot`, 748 MB, sha256 `f4aaade7…34ab`. A server restores this with no re-embedding.

Input: `chunks_v1.jsonl` sha256 `787147ca…4d44`.

## Baseline (TUNE only, retrieval only)

- 60 tune questions; 53 answerable are scored (7 no-answer have no evidence, skipped as in the harness).
- Scorer: `eval_harness.metrics.retrieval_scores` on chunk `text`. Each list is searched to depth 50; hybrid = RRF (k=60) of dense, BM25, SPLADE.
- recall@k = share of evidence parts found in the top k. MRR = 1 / rank of the first evidence chunk, within the top 20. doc hit@5 = the source book is in the top 5.

| Retriever | recall@5 | recall@20 | MRR | doc hit@5 | xb both books@20 | median ms |
|---|---:|---:|---:|---:|---:|---:|
| dense | 0.887 | 0.962 | 0.772 | 1.000 | 0.83 | 15 |
| bm25 | **0.943** | **0.991** | **0.890** | 1.000 | 1.00 | 5 |
| splade | **0.943** | 0.981 | 0.862 | 1.000 | 1.00 | 35 |
| **hybrid** | 0.934 | **0.991** | 0.876 | 1.000 | 1.00 | 54 |

**recall@5 by category** (n: sim 15, ex 9, tab 9, fig 5, mp 9, xb 6)

| | sim | ex | tab | fig | mp | xb |
|---|---:|---:|---:|---:|---:|---:|
| dense | 0.87 | 1.00 | 1.00 | 0.80 | 0.94 | 0.58 |
| bm25 | 0.93 | 1.00 | 1.00 | 1.00 | 1.00 | 0.67 |
| splade | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.50 |
| hybrid | 0.93 | 1.00 | 1.00 | 1.00 | 1.00 | 0.58 |

**recall@5 by book** (xb excluded; n: Park's 17, Khurana 11, Dhingra 10, Bardale 9)

| | Park's | Khurana | Dhingra | Bardale |
|---|---:|---:|---:|---:|
| dense | 0.94 | 0.77 | 1.00 | 1.00 |
| bm25 | 1.00 | 0.91 | 1.00 | 1.00 |
| splade | 1.00 | 1.00 | 1.00 | 1.00 |
| hybrid | 1.00 | 0.91 | 1.00 | 1.00 |

recall@20 is 1.00 everywhere for hybrid except cross-book (0.92).

**Hybrid misses at @5** (diagnostics only, not chased): 1 Khurana simple question (found at rank 6), and 4 of 6 cross-book items where only one of the two books' parts made the top 5. All but one are found by @20.

## What this means

- **Single-book retrieval is near the ceiling.** Plain hybrid already finds the evidence in the top 5 for ~98% of single-book questions. Later steps can't show much gain there.
- **Cross-book is the open gap** (recall@5 0.58). One query has to pull passages from two books, and the top 5 fills with one book. That is the job of the later steps (RAG Fusion's multi-query, the agent's decomposition, graph links).
- **Keyword search does as well as meaning search here.** BM25 ≥ dense on every category. Likely cause: the golden questions were written from the passages and reuse the book's terms (see limits).
- Hybrid trails BM25/SPLADE slightly at @5 (0.934 vs 0.943) because dense's weaker ranks pull some chunks down in the fusion; it matches the best at @20.

## Known limits

- **Ceiling effect / lexical bias:** one writer wrote the questions while reading the passages, so wording overlaps with the book. Real student questions will be fuzzier; the 53-question tune set is too small and too easy to separate retrievers on single-book items. Report this in the paper.
- Small n: one question = 0.019 overall, 0.17 on cross-book.
- doc hit@5 is 1.00 for all retrievers, so it doesn't separate them. For xb it only checks the main book; `xb both books@20` covers the second book.
- Latency is the Mac's (M1, CPU query embedding, local Docker), not a server's.

## Outputs

- Qdrant collection `medical_mbbs_v1` (local Docker) and its snapshot in `data/qdrant/` (git-ignored).
- `data/qdrant/ingest_report.json`: models, timings, checks, snapshot checksum.
- `data/qdrant/sanity_detail.json`, `data/qdrant/baseline_tune_detail.json`: per question, top-20 chunk ids and books (git-ignored: has golden questions).
- `results/phase6_baseline_tune.json`: aggregate metrics and settings only, no book text (committable).

**The test split has never been run.**
