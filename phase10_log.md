# Phase 10: Retrieval tuning (hybrid + graph + LLM reranker)

**Goal:** tune the retrieval step before building the rest of the pipeline.
- **Is in:** does the graph help when it is added to hybrid search, and does an LLM reranker help on top of that?
- **Is not in:** answers and the agent (LangGraph), which come after retrieval is settled.

**His choices** (2026-12-03):
- an **LLM reranker only, no cross-encoder**;
- every LLM call sent **concurrently in batches**, never one after another;
- after seeing tests A–C: **keep hybrid + graph, use the notes collection `medical_mbbs_notes_v1`, add the LLM reranker** to the pipeline.

Scripts:
- `retrieval/fuse_rerank.py`: the tests (modes seeds | rrf | rerank | rerank_nograph);
- `retrieval/retrieve.py`: the pipeline step.

Results: `results/phase10_retrieval_tune.json`. TUNE split only; the test split was not run. Spend **$0.17** (Modal, gpt-oss-20b on L4).

## 1. The graph walk (free: Neo4j + code, no LLM)

It reads only **used** facts (verdict kept or fixed). Rejected facts are never read.

1. **Seeds:** graph terms named in the question. The question's word groups are matched against entity names, 6 words down to 1, longest first, with no overlaps; plurals become singular. One-word seeds need ≥ 4 letters and must not be generic words.
2. **Weight:** a term with many facts says less about where the answer is, so w = 1 / log2(2 + facts). One fact gives 0.63; tuberculosis (365 facts) gives 0.12. Common topics are not dropped, only weighted down.
3. **Hop 1:** every used fact touching a seed votes for the chunk it came from. A fact joining two seeds votes extra.
4. **Hop 2:** from seeds with ≤ 50 facts, through neighbours with ≤ 50 facts, at 0.3 × both weights.
5. **List:** chunks by score, top 50.

**Seed check** (TUNE, 60 questions):
- 55 questions have at least one seed;
- for 21 of the 53 answerable questions, the evidence chunk is in the graph's top 50.

The first check showed 16 everyday words acting as seeds (colour, light, life, group, work, India, dose, …). They were added to the generic-word list once, before tests A–C, and the change is noted in the code.

## 2. The three tests

All tests use the same 53 answerable TUNE questions. The 7 no-answer questions have no evidence chunk and are skipped, as in the harness. The scorer is the harness `retrieval_scores` on chunk `text`, with each list 50 deep and RRF k = 60.

| Test | What goes to the top 5 |
|---|---|
| Phase 6 hybrid | RRF(dense, BM25, SPLADE) |
| **A** | RRF(dense, BM25, SPLADE, **graph**) |
| **B** | A's top 20 + the graph's top 3 not in it (23 passages) → **LLM reranker** |
| **C** | hybrid top 23 (**no graph**) → the same LLM reranker |

**Reranker:**
- model: `openai/gpt-oss-20b` @ `6cee5e81ee83917806bbde320786a8fb61efebee`, vLLM 0.34.0, 1× L4, temperature 0, reasoning low;
- it reads the question and the **whole pool in one call** (passages as stamp + plain body) and returns the 10 most useful passage numbers, best first, as JSON-schema output. The rest of the pool follows in RRF order;
- 106 calls per test (2 collections × 53), 32 at a time.

### Results

**Notes collection `medical_mbbs_notes_v1`** (the chosen one):

| | recall@5 | recall@20 | MRR | cross-book, both books in top 5 |
|---|---|---|---|---|
| hybrid (Phase 9) | 0.934 | 0.991 | 0.861 | 0.67 |
| A: hybrid + graph, RRF | 0.830 | 0.991 | 0.653 | 0.83 |
| **B: hybrid + graph + reranker** | **0.981** | 0.991 | 0.868 | **1.00** |
| C: hybrid + reranker, no graph | 0.981 | 0.991 | 0.869 | 1.00 |

**Old collection `medical_mbbs_v1`:**

| | recall@5 | recall@20 | MRR | cross-book, both books in top 5 |
|---|---|---|---|---|
| hybrid (Phase 6) | 0.934 | 0.991 | 0.876 | 0.83 |
| A: hybrid + graph, RRF | 0.887 | 0.991 | 0.665 | 0.83 |
| B: hybrid + graph + reranker | 0.972 | 0.991 | 0.924 | 1.00 |
| C: hybrid + reranker, no graph | 0.972 | 0.991 | 0.877 | 1.00 |

**recall@5 by category, test B on the notes collection:** simple, exact term, table, figure and multi-part all score 1.00; cross-book scores 0.83 (hybrid alone: 0.58).

### What the numbers say

- **The graph in plain RRF hurts** (A). The graph list alone has recall@5 0.28, and in RRF it gets an equal vote with three much better lists.
- **The reranker is the gain** (B, C). recall@5 goes from 0.934 to 0.97–0.98, and cross-book recall@5 from 0.58 to 0.75–0.83.
- **The graph adds no new evidence.** In B, no evidence chunk in the final top 5 came only from the graph: every one was already in hybrid's top 20.
  - recall@5 is the same with and without the graph on both collections (one question swaps each way).
  - On the old collection, MRR is higher with the graph (0.877 → 0.924; 6 questions up, 2 down), because the graph changes the order in which the reranker sees the pool.
  - On the notes collection the same effect cancels out (0.869 vs 0.868; 4 up, 4 down).
- **Decision (his):** keep hybrid + graph + reranker on the notes collection (test B). The graph stays in the pool at no measured cost and is ready for questions that follow fact links. It also has guaranteed places in the pool.
- **Small set:** one question is 0.019 recall@5, and one cross-book question is 0.17.

### Run details

| | Test B | Test C |
|---|---|---|
| Valid JSON replies | 105/106 (1 cut at max tokens → RRF order) | 106/106 |
| Short rankings (fewer than 10 numbers, filled in RRF order) | 5 | 5 |
| Tokens in / out per call | 6,475 / 196 | 6,742 / 201 |
| Wall time, 106 calls, 32 at a time | 193 s | 194 s |
| Cold start | 153 s | 91 s |
| GPU $ (own log, container stopped right after) | 0.079 | 0.066 |

The median latency per call (about 45 s) comes from 32 calls sharing one L4. In the smoke test (2 questions sent together), a rerank took 10–14 s, which is slow for a live app. The answer-model GPU choice (L4 vs L40S) is a deploy decision.

## 3. The pipeline step: `retrieval/retrieve.py`

- `retrieve(question)` returns the top 5 chunks with chunk_id, book, type, stamp, chapter, heading path, PDF and printed pages and `text` for citations, plus the pool, the reranker order, the seeds and timings.
- `retrieve_many(questions)` runs local search for all questions first, then sends every rerank call concurrently (32 at a time).
- It reuses the exact test B code (`fuse_rerank.lists_for`, `rerank_pool`, `rerank_call`) on `medical_mbbs_notes_v1`.
- **Smoke check** (tab-kh-02 and xb-04, sent together):
  - pools identical to test B;
  - evidence in the top 5: 1/1 and 2/2;
  - JSON valid;
  - citation fields present;
  - $0.029.

## Cost

| Item | USD |
|---|---|
| Test A (local) | 0.00 |
| Test B reranker (gpt-oss-20b, L4) | 0.079 |
| Test C reranker | 0.066 |
| `retrieve.py` smoke check | 0.029 |
| **Phase 10 so far** | **0.174** |

## Known limits

- TUNE has 53 answerable questions, 6 of them cross-book. The test split is untouched.
- The reranker sees the stamp + plain body, not the note.
- The rerank prompt was written once, before the runs, with no question-specific wording. It is not tuned.
- The graph walk matches question words to entity names by exact words only (with plurals). Synonyms are not matched.

## Outputs

- `retrieval/fuse_rerank.py`, `retrieval/retrieve.py`: code (committable).
- `results/phase10_retrieval_tune.json`: settings, tests A–C metrics, reranker run stats, no book text (committable).
- **Git-ignored** (questions and chunk ids): `data/retrieval/seeds_tune.json`, `test_a_detail.json`, `test_b_detail.json`, `test_c_detail.json`.
