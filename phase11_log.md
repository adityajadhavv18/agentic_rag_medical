# Phase 11: Answer layer and first answer accuracy

**Goal:** add the answer step on top of the Phase 10 retrieval and measure the first answer accuracy on TUNE. It gives the starting score that CRAG (step 12) and the support check (step 13) are compared against. The test split was not run.

**His choices** (2026-12-03, "go for it"):
- a $2 hard stop;
- answers of 2–6 sentences or a short list;
- gpt-oss reasoning effort low;
- the per-sentence support check later, as its own step;
- every call concurrent.

Script: `answer/answer.py` (modes smoke | tune). Results: `results/phase11_answers_tune.json`. Spend **$0.65** (Modal GPU, own log).

## 1. Setup

| | |
|---|---|
| Retrieval | `retrieval/retrieve.py` (Phase 10): hybrid + graph on `medical_mbbs_notes_v1`, RRF, gpt-oss-20b reranker, top 5 |
| Answer model | `openai/gpt-oss-20b` @ `6cee5e81ee83917806bbde320786a8fb61efebee`, vLLM 0.34.0, 1× L4, temperature 0, reasoning low, max 2,048 tokens |
| What it reads | `[n] <stamp> (p. <printed pages>)` + chunk `text` (tables as HTML), 5 passages |
| Prompt | answer every part in 2–6 sentences or a short list, in the books' own terms, numbers and doses; cite [n] after each sentence; no facts beyond the passages; if not answered, reply exactly "I don't know based on the provided documents." |
| Citations | [n] mapped in code to book + printed pages + chunk id |
| Judge | `Qwen/Qwen3-32B-FP8` @ `aa55da1ecc13d006e8b8e4f54579b1ea8c3db2df`, 1× L40S (the fixed judge) |
| Scores | **correctness** (cricket GRADE prompt unchanged: correct 1 / partial 0.5 / wrong 0; an answerable question that was declined = 0 in code; a no-answer question = its abstention score) + harness `score_run` (RAGAS 0.3.1 faithfulness, answer relevancy, context precision and recall; abstention; refusal rule) |
| Concurrency | reranks, answers and judge calls 32 at a time; RAGAS on its own async workers |

The harness contexts are exactly the blocks the model read, so faithfulness is judged on the same text and retrieval_scores still find the evidence inside them.

**Smoke test** (sim-kh-02, tab-pk-01, mp-dh-03, xb-04, na-08):
- 5/5 correct, the no-answer question declined;
- citations mapped (xb-04 cited Khurana pp. 71–72 and Park's p. 363);
- all scores present.

## 2. Results: 60 TUNE questions

| Score | Value |
|---|---|
| **Correctness, all 60** | **0.975** |
| Correctness, 53 answerable | 0.972 |
| **Abstention, 7 no-answer** | **1.00** (7/7 declined) |
| False refusals, answerable | 0.00 |
| Faithfulness | 0.962 |
| Answer relevancy | 0.929 |
| Context precision | 0.929 |
| Context recall | 1.00 |
| Evidence recall@5 / MRR (retrieval, same run) | 0.972 / 0.865 |

**By category (correctness, n):**

| simple | exact term | table | figure | multi-part | cross-book | no-answer |
|---|---|---|---|---|---|---|
| 1.00 (15) | 1.00 (9) | 1.00 (9) | 0.90 (5) | 1.00 (9) | 0.83 (6) | 1.00 (7) |

**By book** (cross-book and no-answer excluded):
- Park's 1.00 (17);
- Khurana 0.95 (11);
- Dhingra 1.00 (10);
- Bardale 1.00 (9).

**The two misses:**
- **fig-kh-01: partial.** Retrieval found the evidence (recall@5 1.0), but the answer left out part of what was asked; faithfulness 0.67.
- **xb-03: wrong.** A cross-book question whose evidence was not in the top 5 (recall@5 0.0, as in Phase 10 test B on this collection). The model answered from what it had instead of declining.

The misses are kept as diagnostics. They are not tuned against.

**Answers:**
- median 42 words (max 119);
- 0 cut at max tokens;
- 60/60 reranker replies in valid JSON;
- 2 answered questions with no [n] citation (sim-pk-07, xb-10; both correct). The support check (step 13) will enforce citations.

## 3. Time and cost

| | Value |
|---|---|
| 60 retrievals (local search + rerank) | 116 s wall |
| 60 answers | 30 s wall |
| Judging (RAGAS + abstention + correctness) | 404 s wall |
| Answer call alone, median | 12.7 s (1,723 tokens in, 99 out), with 32 in flight |
| Latency per question, p50 / p95 | 55 s / 100 s, **with 32 questions in flight on one L4** (not a single-user number) |

A single user's question is estimated at about 15–25 s (rerank 10–14 s + answer) on the L4. That's a deploy decision.

| Item | USD |
|---|---|
| gpt-oss-20b, L4 (smoke + tune, one container) | 0.18 |
| Qwen3-32B judge, L40S (smoke + tune, one container) | 0.47 |
| **Phase 11 total** | **0.65** (hard stop $2) |

**Problem and fix:**
- The tune run's cost and stop filter only looked at containers started during that run. It missed the two containers kept warm from the smoke test, so it recorded $0 and did not stop them.
- The gpt-oss container stopped on its own after its idle window. The Qwen container stayed up idle for about 5 minutes until it was stopped by hand.
- Fixed in code: stop and cost now use the phase start time. The cost above is read from the lifecycle logs after the run.

## Known limits

- n = 60, one judge, one run. One question is 0.017 of correctness.
- TUNE questions reuse the books' wording, so they are easier for retrieval than real student questions.
- Correctness and RAGAS use the same judge (Qwen3-32B), which is a different model family from the answer model (no self-grading).

## Outputs

- `answer/answer.py`: code (committable).
- `results/phase11_answers_tune.json`: settings, scores, per-question scores (no text), time and cost (committable).
- **Git-ignored:** `data/answers/smoke_answers.json` and `tune_answers.json` (questions, answers, references, chunk ids).
