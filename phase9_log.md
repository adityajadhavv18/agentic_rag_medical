# Phase 9: Contextual notes

**Goal:** give every chunk a short note, written with its section in view, that names what the chunk is about. Index the note with the chunk and measure whether search finds the right chunks more often. Retrieval only; the answer model does not see the notes in this phase.

**Choices** (his, 2026-12-02, "go with your recommendations"):
- go straight from pilot to full run if the checks pass: under 2% "This chunk…" starts, at least 97% of notes with every number found in the source, projection at most $2.5;
- the answer model does not see the notes yet (decided in the pipeline phase), so the gain measured here is search only;
- notes under 60 words, so stamp + note + chunk fits the 512-token dense model.

Scripts: `notes/notes.py` (pilot / run / status), `ingest/qdrant_ingest.py --notes`, `ingest/baseline_retrieval.py tune --collection medical_mbbs_notes_v1`.
Spend: **$1.36** (Modal, L40S, own log).

## 1. Writing the notes

| Setting | Value |
|---|---|
| Model | `Qwen/Qwen3-14B-FP8` @ `9a283b4a5efbc09ce247e0ae5b02b744739e525a`, vLLM 0.34.0, 1× L40S |
| Mode | non-thinking, temperature 0, max 160 tokens |
| Prompt | v3: instructions first, then a fixed 6,000-character window of the section, then the chunk. Shared text sits at the front, so the GPU's prefix cache reuses it |
| Load | 64 requests at once, chunks in reading (section) order |
| Input | 12,271 text + table chunks. The 320 index / front-matter chunks get no note |

**Checks in code**, per note:
- **starts_this:** regex for notes opening "This/The chunk / section / passage / table / text / excerpt";
- **numbers_ok:** every number in the note must appear in the chunk or its section window, which catches made-up doses and figures;
- if either check fails, the model is asked **once** more with the reason;
- **no note** if a number is still missing after the retry, or the reply was cut at 160 tokens.

**Pilot** (same 30 + 122 section-ordered chunks as Phases 7 and 8):

| | quality 30 | throughput 122 |
|---|---|---|
| final "This chunk" starts | 0.0% | 0.0% |
| final numbers OK | 96.7% | 99.2% |
| words median / max | 53 / 95 | 55 / 104 |
| projected full run | — | $1.65 |

All three auto-continue conditions were met on the 122, and the run continued on its own.

**Full run:** 12,271 chunks in 39.2 min (5.2 chunks/s), 0 errors.

| Result | Value |
|---|---|
| Chunks with a note | **11,886** (96.9%) |
| No note: a number not in the source | 79 |
| No note: cut at max tokens | 318 |
| "This chunk" starts: first try → final | 7.0% → 0.1% |
| Numbers OK: first try → final | 98.2% → 99.4% |
| Retried | 8.7% |
| Words median / max | 52 / 147 |
| Notes over 60 words | 3,748 (31.5%); the model often ran past the target |
| Tokens in / out per chunk | 1,543 / 97 |

**Eye check:** one reader, 20 random notes (seed 20261202), each read against its chunk:
- **18/20 faithful and useful**;
- **0 invented outside facts**;
- #2 adds a precaution (a time limit) taken from the neighbouring chunk in the same section window;
- #15 garbles two facts into one sentence.

## 2. New Qdrant collection `medical_mbbs_notes_v1`

- Index text = stamp + note + plain chunk body. The 705 chunks without a note keep stamp + body.
- Same three vectors as Phase 6: dense `BAAI/bge-small-en-v1.5`, BM25 `Qdrant/bm25` (IDF), SPLADE `prithivida/Splade_PP_en_v1`. The note is kept in the payload.
- The Phase 6 collection `medical_mbbs_v1` is untouched.
- **Length:** bge tokens median 385, max 539. 8 texts are over 512, so the dense model cuts their tail. BM25 average length rose from 116 to 154 words.
- **Build:** on the Mac, free, under caffeinate, 2 h 52 min (dense 27 min, SPLADE 2 h 24 min, upload 19 s). The laptop slept once, and the job resumed after wake.
- **Checks:** 12,591 points (park_psm 6,600, khurana_ophthal 2,321, dhingra_ent 1,805, bardale_fmt 1,865), book filter works, payload indexes on book_id / chapter_n / type, status green.
- **Snapshot:** `data/qdrant/medical_mbbs_notes_v1-…-2026-12-02-06-48-06.snapshot` (748 MB, sha256 `74e14fe0…`).

## 3. TUNE comparison (retrieval only, no LLM, free)

The same golden TUNE set as Phase 6 (60 questions, 53 answerable), the same harness scorer on chunk `text`, RRF k = 60, list depth 50. The TEST split was not run.

| Retriever | recall@5 | recall@20 | MRR | cross-book both@20 |
|---|---|---|---|---|
| dense | 0.887 → 0.868 | 0.962 → 0.962 | 0.772 → 0.768 | 0.83 → 0.83 |
| bm25 | 0.943 → **0.972** | 0.991 → 0.991 | 0.890 → 0.901 | 1.00 → 1.00 |
| splade | 0.943 → 0.953 | 0.981 → 0.981 | 0.862 → 0.852 | 1.00 → 1.00 |
| **hybrid** | 0.934 → 0.934 | 0.991 → 0.991 | 0.876 → 0.861 | 1.00 → 1.00 |

(old collection → notes collection)

**Questions that changed at recall@5** (one question ≈ 0.019 recall):
- hybrid: 1 better (sim-kh-02), 1 worse (fig-pk-01);
- bm25: 2 better (sim-kh-02, xb-03), 0 worse;
- splade: 2 better (xb-09, xb-10), 1 worse (xb-05);
- dense: 3 better (sim-kh-02, sim-kh-06, mp-kh-02), 4 worse (sim-pk-01, fig-kh-01, fig-kh-02, xb-09).

**By category:**
- dense loses on figures (recall@5 0.80 → 0.40, n = 5);
- simple questions gain for dense, bm25 and hybrid (one Khurana question each);
- no other category moves at recall@5.

**Verdict:** a tie. The hybrid search we would use is unchanged at recall@5 and recall@20, and slightly lower on MRR. BM25 alone gains 2 questions. Every change is 1–4 questions out of 53, within noise for a set this small.

The old collection was already near the ceiling (hybrid recall@20 0.991), which leaves little room for notes to help.

**Latency** (median ms) roughly doubled: hybrid went from 54 to 98. Part of this is longer index text and bigger sparse vectors, part is a different machine state (just after wake, on battery charge). It is not a clean timing comparison.

## Problems and fixes

- **The token counter reported median = max (387).** Padding was on; fixed with `no_padding()`.
- **SPLADE was slower than planned** (1.4 texts/s instead of about 2): the texts are longer with the note. It ran 2 h 24 min instead of about 95 min.
- **Notes ran long.** 31.5% of notes are over the 60-word target. Only 8 index texts pass the dense model's 512-token limit, so the effect is small.

## Known limits

- The TUNE set is 53 answerable questions, and its ceiling is already high; it cannot show small gains.
- The eye check is n = 20 with one reader.
- The answer-model effect of notes is not measured yet; that belongs to the pipeline phase.

## Cost

| Item | USD |
|---|---|
| Qwen3-14B L40S: pilot + full run (own log) | 1.36 |
| Qdrant build and TUNE eval (local Mac) | 0.00 |
| **Phase 9 total** | **1.36** |

**Hard stop for KG + notes:** $10. Used: Phase 8 $5.33 + Phase 9 $1.36 = **$6.69**, so $3.31 is left.

## Outputs

- **`notes/notes.py`**, `ingest/qdrant_ingest.py` (`--notes`), `ingest/baseline_retrieval.py` (`--collection`): code, committable.
- **`results/phase9_notes.json`:** settings, pilot, run and full-run stats plus the eye-check summary, no book text (committable).
- **`results/phase9_notes_tune.json`:** TUNE scores for the notes collection, same format as `phase6_baseline_tune.json` (committable).
- **Git-ignored** (book text):
  - `data/notes/notes_v1.jsonl`, `data/notes/eye_notes.md`;
  - `data/qdrant/ingest_report_notes.json`, `ingest_notes.log`, `notes_tune_detail.json`;
  - the snapshot.
