# Phase 12: Corrective RAG (CRAG) between retrieval and the answer

**Goal:** check the chunks before answering and fix the search when they are weak. Measure it against the Phase 11 answer layer. TUNE only; the test split was not run.

**His choices** (2026-12-03):
- **LLM only, no classifier**;
- 15 extra tune questions;
- the grade inside the reranker call;
- a $2 hard stop;
- no web search;
- one corrective round.

Script: `answer/crag.py` (modes smoke | tune). Questions: `data/golden/golden_mbbs_crag_tune_v1.jsonl` (git-ignored; checked by `ingest/check_golden.py crag`). Results: `results/phase12_crag_tune.json`. Spend **$0.89** (Modal GPU, own log).

## 1. Design

```
question -> Phase 10 pool (hybrid + graph, notes collection, RRF + 3 graph places)
         -> GRADED rerank (gpt-oss-20b): ranking + one grade for its top 5: enough | partial | none
   enough         -> answer from the top 5 (the Phase 11 path)
   partial | none -> one corrective round:
        rewrite: gpt-oss writes 1-3 short searches, each with a book (or "any"); it sees the question and the
                 stamps of what was found, not the text
        search:  dense + BM25 + SPLADE + graph per search, filtered to its book, RRF, top 10 new chunks
        pool:    the first top 5 KEPT (never dropped, cricket 3f) + new chunks (max 23) -> graded rerank again
        still none -> the no-answer line, no generation; else answer from the new top 5
```

**Paired comparison in one run:**
- every question gets the baseline answer from its first graded top 5;
- questions where CRAG fired also get a CRAG answer;
- both are judged by Qwen3-32B as in Phase 11 (harness `score_run` + correctness).

This way, reranker run-to-run noise can't fake a difference.

## 2. The 15 extra tune questions

- **8 reworded** (`rw-`, 2 per book): the answer is in the books, asked in a student's words without the book's terms. Evidence chunks were drawn at random (seed 20261203) from text chunks not used by any golden question.
- **7 near-miss no-answer** (`nm-`): the books cover the topic but not the exact fact asked (THC half-life, tinnitus masker frequency, fingerprint database size, adenoidectomy death rate, share of Fuchs patients needing a transplant, contact time for superoxidized water, LOCS III examiner agreement).
  - Each was checked as absent by searching all chunks and reading the related sections.
  - One candidate (the fatal dose of cannabis) turned out to be **in** Bardale and was dropped.
- `check_golden.py crag`: 0 problems. The existing 100 golden entries in `golden_map.json` are unchanged.

## 3. Results: 75 TUNE questions (60 + 15)

| | Baseline (no CRAG) | CRAG |
|---|---|---|
| **Correctness, all 75** | **0.980** | 0.967 |
| Correctness, original 60 | 0.975 | 0.958 |
| Correctness, new 15 | 1.000 | 1.000 |
| Abstention (14 no-answer) | 1.00 | 1.00 |
| False refusals (61 answerable) | 0.016 (1) | 0.016 (1) |
| Faithfulness | 0.967 | 0.948 |
| **Fixed / broken** | | **0 fixed, 1 broken (tab-pk-03)** |

**How often CRAG fired:**
- 41 of 75 questions (55%);
- first grades: enough 34, partial 27, none 14.

**Grade quality:**

| First grade | Answerable questions | Evidence actually in the top 5 |
|---|---|---|
| enough | 34 | 32 |
| partial | 27 | **27** |
| none | 0 | — |

All 14 no-answer questions were graded none.

**Why CRAG didn't help here:**
1. **The grader is too cautious.** Every answerable question it called partial already had its evidence in the top 5. Those 27 corrective rounds had nothing to fix.
2. **The answer model already declines on its own.** All 14 no-answer questions were declined in the baseline too, so CRAG's "still none → decline" adds nothing on this set.
3. **When it misses, the grader says enough.** The two misses (xb-03, evidence absent, and xb-09, half the evidence) were graded enough, so CRAG never looked. In this run the answer model declined xb-03 instead of answering wrongly, as it had in Phase 11.
4. **Adding chunks can disturb a right answer.** In tab-pk-03, the evidence stayed in the top 5, but the extra egg-allergy chunks changed the answer and the judge marked it wrong.
5. **The new reworded questions were not hard enough.** The baseline answered all 8 correctly, so they could not show a gain.

**Free check on the saved run:** firing CRAG on **none only** would have fired on the 14 no-answer questions only, with 0 fixed and 0 broken (tab-pk-03 was graded partial).

**Grade inside the reranker vs Phase 10:** recall@5 on the 53 answerable original questions was 0.972 vs 0.981 in Phase 10 test B, one question apart, within run-to-run noise. Cross-book: both books in the top 5 1.00 vs 1.00.

**Replies:** 75/75 first reranks, 41/41 rewrites and 41/41 second reranks returned valid JSON.

## 4. Time and cost

| | Value |
|---|---|
| Graded reranks (75) | 154 s wall |
| Corrective round (41: rewrite + searches + rerank) | 72 s wall |
| Answers (102) | 42 s wall |
| Judging (75 baseline + 41 CRAG) | 700 s wall |
| Latency p50, baseline / CRAG / CRAG when it fired | 64 s / 75 s / 108 s, **with 32 questions in flight** (not single-user numbers) |

| Item | USD |
|---|---|
| gpt-oss-20b, L4 (smoke + tune) | 0.17 |
| Qwen3-32B judge, L40S (smoke + tune) | 0.73 |
| **Phase 12 total** | **0.89** (hard stop $2) |

Both containers were stopped by the code as soon as their part ended (the Phase 11 stop fix worked).

## Known limits

- 75 questions, one judge, one run. One question is 0.013 of correctness.
- The baseline is already near the ceiling on TUNE (0.98), so a corrective layer has little room on this set.
- The grade comes from the same call that ranks. A separate grading call was not tried, because the ranking did not get worse.

## Outputs

- `answer/crag.py`, plus `ingest/check_golden.py` (new `crag` mode): code (committable).
- `results/phase12_crag_tune.json`: settings, scores, grade quality, firing, per-question scores (no text), time and cost (committable).
- **Git-ignored:**
  - `data/golden/golden_mbbs_crag_tune_v1.jsonl` and the updated `golden_map.json`;
  - `data/answers/crag_smoke.json` and `crag_tune.json` (questions, both answers, searches).

---

# Phase 12b: trigger CRAG on the answer model's "I don't know"

**Why:** in Phase 12 the grade inside the reranker was a poor trigger. It fired on 27 answerable questions whose evidence was already in the top 5 (and broke tab-pk-03), and it said "enough" on the real miss xb-03. In xb-03 it was the answer model that noticed the gap and said "I don't know".

**His choice** (2026-12-04): trigger the corrective round when the answer model says "I don't know"; add harder cross-book questions.

Script: `answer/crag_idk.py` (modes smoke | tune). Results: `results/phase12b_idk_trigger.json`. Spend **$0.39** (smoke + tune; Phase 12 total $1.28 of $2).

## 1. Design

```
question -> Phase 10 pool -> rerank -> top 5 -> answer
   answered       -> done (a right answer is never touched)
   "I don't know" -> one corrective round, Phase 12 code unchanged:
                     rewrite (1-3 searches, each with a book) -> filtered searches -> first top 5 KEPT + new (max 23)
                     -> rerank -> answer again (the model may still say "I don't know")
```

- **No unasked re-runs:** the 75 Phase 12 questions reuse their saved Phase 12 baseline (top 5, answer, judged scores). Only their "I don't know" answers got the corrective round and were judged.
- The 6 new questions got the same baseline code fresh in this run, then the same trigger.
- Judge: Qwen3-32B as in Phases 11 and 12.

## 2. Six hard cross-book questions (`xb-h01`..`xb-h06`)

- Added to `golden_mbbs_crag_tune_v1.jsonl` (git-ignored); `check_golden.py crag`: 0 problems; the old 96 map entries are unchanged.
- Each asks one fact from each of two books, in plain words, without the other book's terms.
- Topics: quinine (ear + eye), maternal rubella (lens + hearing mnemonic), Battle sign + temporal bone fracture type, organophosphate insecticides + antidote dose, cataract share of blindness + commonest type, rhinosporidiosis organism + tear-sac infection.
- They were written once and **not filtered on results**. A free local check after writing (no LLM):
  - 4 of 6 have one book's evidence outside plain hybrid's top 5;
  - for xb-h04 and xb-h05 one book's evidence is not even in the 23-passage pool;
  - xb-h01 and xb-h06 turned out easy.

## 3. Results: 81 TUNE questions

| | Baseline | "I don't know" trigger |
|---|---|---|
| **Correctness, all 81** | 0.963 | **0.975** |
| Original 60 | 0.975 | 0.983 |
| Phase 12 extra 15 + 6 hard cross-book (21) | 0.929 | 0.952 |
| **Cross-book, all 12** | 0.792 | **0.875** |
| Abstention (14 no-answer) | 1.00 | 1.00 |
| False refusals (67 answerable) | 0.030 (2) | **0.00** |
| **Fixed / broken** | | **2 fixed (xb-03, xb-h04), 0 broken** |

**Firing:** 16 of 81 questions. These were the 14 no-answer questions, all still declined after the round, plus 2 answerable questions:
- **xb-03:** 0 → 0.5. The Khurana search brought in the eye-book evidence (evidence parts in the top 5 went from 0 to 1 of 2). The Park's search found a different vitamin A passage, not the dose-timing one.
- **xb-h04:** 0 → 0.5. It now answers the insecticide part. The rewriter sent the antidote search to Park's instead of Bardale (wrong book), so the dose was not found, and the model said "I don't know" for that part.

**Not caught (the trigger cannot see these):**
- **xb-h03: 0.5, an answer-reading error.** Both evidence chunks were in the top 5, but the answer swapped the fracture type. This is a case for the support check (step 13).
- **xb-h05: 1.0.** One evidence chunk was missing, but the answer used other survey figures from Park's that the judge accepted.
- **Run-to-run noise:** in the smoke run xb-h04 answered half the question instead of declining, so the trigger did not fire. Partial "the passage does not say" answers slip past a trigger that needs "I don't know" at the start.

**Replies:** 16/16 rewrites and 16/16 reranks returned valid JSON.

## 4. Time and cost

| | Value |
|---|---|
| 6 new baselines | 26 s wall |
| Corrective round + answers (16) | 38 s wall |
| Judging (6 + 16) | 137 s wall |
| Latency p50, all / when fired | 63 s / 54 s (saved Phase 12 latencies under load + this round) |

| Item | USD |
|---|---|
| gpt-oss-20b, L4 (smoke + tune) | 0.11 |
| Qwen3-32B judge, L40S (smoke + tune) | 0.28 |
| **Phase 12b total** | **0.39** (own hard stop $1) |

Both containers were stopped by the code.

## Known limits

- The baseline for the 75 questions comes from the saved Phase 12 run, not a fresh one. That's paired per question, and the corrective answers are judged by the same judge.
- Only 2 answerable questions fired: the gain is 2 questions (0.025 of correctness on 81).
- 6 hard cross-book questions is a small set.

## Outputs

- `answer/crag_idk.py`: code (committable).
- `results/phase12b_idk_trigger.json`: settings, scores, firing, per-question scores (no text), cost (committable).
- **Git-ignored:** `data/golden/golden_mbbs_crag_tune_v1.jsonl` (now 21 questions) and the updated `golden_map.json`; `data/answers/crag_idk_smoke.json` and `crag_idk_tune.json`.
