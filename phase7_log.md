# Phase 7: Self-hosted LLMs on Modal (servers + pilots)

**Goal:** replace OpenAI with two open-weight models on Modal, from different families so the judge never grades its own answers. Then pilot both before any full run.

**Choices** (his, 2026-11-29, "go with your recommendations"):
- small harness fix: an unknown (self-hosted) model gets no cost line instead of $0;
- notes are piloted too, so the Phase 9 cost is measured;
- gpt-oss tried on an L4 first;
- the draft KG schema from the handoff is used only to measure (final schema = Phase 8);
- code in `llm/`.

Scripts: `llm/modal_llm.py` (servers + usage), `llm/pilot.py` (pilots). Spend: **$1.22** (GPU $1.06 + download/CPU), from Modal credits.

## Servers (Modal app `mbbs-llm`)

| | Worker + judge | Answer model |
|---|---|---|
| Model | `Qwen/Qwen3-32B-FP8` | `openai/gpt-oss-20b` |
| Revision (pinned) | `aa55da1ecc13d006e8b8e4f54579b1ea8c3db2df` | `6cee5e81ee83917806bbde320786a8fb61efebee` |
| Served name | `qwen3-32b-fp8` | `gpt-oss-20b` |
| GPU | 1× L40S ($1.95/h) | 1× L4 ($0.80/h) |
| vLLM | 0.34.0, max-model-len 16384, gpu-mem 0.92 | 0.34.0, max-model-len 16384, gpu-mem 0.90 |
| Mode | non-thinking set on the server (`--default-chat-template-kwargs {"enable_thinking": false}`); temperature 0 | `reasoning_effort="low"` per request; temperature 0 |
| Weights on volume `mbbs-llm` | 34.3 GB | 41.3 GB (repo also ships `original/` and `metal/` copies) |
| Container boot (start → ready) | 139 s | 184 s |

- **Access:** every request needs the server's API key (vLLM `--api-key`). The keys are in the Modal Secret `mbbs-llm-keys` and the git-ignored `.env`. The Modal URL itself is public, but without the key a request is refused.
- **Limits:** scale to zero after 300 s idle; at most 1 container per model.
- **Download:** weights were fetched once by a CPU-only job, so no GPU was billed for it. Servers run with `HF_HUB_OFFLINE=1`.
- **Cost tracking:** each container writes its start, ready and stop times to `usage/<model>/<task>.json` on the volume. `uv run llm/modal_llm.py usage` turns them into GPU $; `modal billing report` agrees (L40S $0.41 vs own log $0.44 mid-run).
- **Harness wiring:** `OPENAI_BASE_URL` / `OPENAI_API_KEY` / `JUDGE_MODEL` point at Qwen, so the RAGAS and abstention judge calls go there. Answer calls use their own client on the gpt-oss URL. The real OpenAI key is never loaded.

## Pilot 1: Qwen3-32B on 30 chunks

- **Chunks:** seeded (20261129). 6 text chunks (≥ 100 tokens) per book, plus 6 tables (Park's 2, Khurana 1, Dhingra 1, Bardale 2).
- **Load:** 32 requests at once.
- **Triples:** vLLM structured output (JSON schema with entity and relation enums), max 15 triples per chunk, quote ≤ 40 words. The LLM reads text chunks as `text`, and tables as their plain body.
- **Notes:** cricket's section-mode prompt adapted. The LLM reads the stamp, ≤ 12,000 characters of the section around the chunk, and the chunk.

| KG triples | |
|---|---:|
| JSON valid (schema) | 30/30 |
| Triples | 244 (8.1 per chunk; 7 chunks gave 0, 8 hit the cap of 15) |
| Quote word for word in the chunk | **97.5%** (98.0% ignoring case) |
| Cut off at max tokens | 0 |
| Tokens per chunk in / out | 581 / 680 |
| Throughput | 239 output tok/s (all requests together) |
| Wall time | 85 s (median request 47 s, slowest 85 s) |

The 6 bad quotes: 2 had list numbers glued onto the stem sentence, 2 used "..." to join two places, and 2 were paraphrased. All 6 would be rejected by the Phase 8 rule. On a quick read, some triples are weak or wrong (a vitamin "TREATS dietary deficiency", a programme `PART_OF` another programme): schema and prompt work for Phase 8.

| Notes | |
|---|---:|
| Words, median / max | 39 / 57 (limit "under 60") |
| Start with "This chunk/section" | 2 of 30 |
| Tokens per chunk in / out | 2,507 / 68 |
| Wall time | 54 s |

**Projection to all 12,591 chunks** (pilot wall time / 30 × 12,591, L40S):

| | GPU hours | $ |
|---|---:|---:|
| KG triples | 9.9 | 19.37 |
| Notes | 6.4 | 12.37 |
| **Total** | **16.3** | **31.74** |

**This is over the agreed ~$12 limit, and over the whole ~$25 balance.** Why it's slow:
- The 32B model leaves only ~6 GB of the L40S for the KV cache (my estimate: ~23k tokens, i.e. ~18 requests at once). So the GPU can't batch more requests, and throughput stays at ~240 tok/s.
- Triples are output-heavy (680 tokens per chunk). Notes are input-heavy (2.5k tokens per chunk of section context).

The projection is a little pessimistic (a 30-chunk batch has a slow tail), but the output-token rate gives the same ~10 GPU-hours for triples. By the rule in the handoff, the fallback (Qwen3-14B) now applies, pending his decision.

## Pilot 2: gpt-oss-20b on 5 TUNE questions

- **Questions:** one per category (sim, tab, mp, xb, na), seeded.
- **Contexts:** Phase 6 hybrid RRF top 5, as chunk `text`.
- **Prompt:** answer only from the passages, cite [n], and decline with "I don't know based on the provided books." when the answer isn't there.

| | |
|---|---:|
| Loads on L4 | yes (no fallback needed) |
| Latency, median / max | 2.5 s / 4.9 s (warm) |
| Tokens per question in / out | 1,784 / 79 |
| Cut off | 0 |
| GPU $ per question (latency × L4 rate) | $0.00055 |

- 3 answers came back with citations.
- The no-answer item was declined (correct).
- The cross-book item was also declined, because the hybrid top 5 held only one of its two books: the Phase 6 cross-book gap, now visible in answers.

## Pilot 3: judge wiring (Qwen grades the 5 answers through the harness)

- **First try:** `answer_relevancy` was missing on every question. This project had resolved **ragas 0.4.4**, which crashes in its own usage tracking (`EmbeddingUsageEvent`) with FastEmbed embeddings; it also warned "1 generation instead of 3".
- **Fix:** pinned `ragas==0.3.1`, the version locked in every earlier track (cricket, fusion, the harness itself). Re-run: all 4 RAGAS metrics are present on all answerable items, the no-answer item got an abstention score, and there were no errors or warnings.
- The judge took 46 s for 5 questions (warm server).
- `judge_cost_usd` is now absent (not $0) for a self-hosted judge; GPU cost comes from the usage log.

These 5-question scores are a wiring check only, not a result.

## Cost (this phase)

| Item | $ |
|---|---:|
| Qwen3-32B L40S container (alive 1,139 s, served pilots 1 and 3) | 0.62 |
| gpt-oss L4 container (alive 521 s) | 0.12 |
| Qwen3-14B L40S container (alive 606 s, pilot 4) | 0.33 |
| Downloads + CPU/RAM (4 short CPU apps) | 0.15 |
| **Total (Modal billing, today)** | **≈ 1.22** |

Month so far: $5.28 metered, all covered by credits. About $24.7 left.

## Problems and fixes

| Problem | Fix |
|---|---|
| Two `modal run` downloads at once clashed on web endpoint names | Ran them one after the other |
| My `vllm serve --help=all` flag check printed false for every flag (broken check) | Flags confirmed by the real boot (server started with all args) |
| L40S capacity queue on first request (~1–2 min) | Waited; nothing billed while queued |
| ragas 0.4.4 crash in `answer_relevancy` | Pinned ragas 0.3.1, as in all earlier tracks |
| Harness logged a self-hosted judge's cost as $0 | Harness: no `judge_cost_usd` line when the model has no token price (backward-compatible) |

## Decision (his, 2026-11-29): 14B fallback + trims

**Rule applied.** The 32B projection ($31.7) broke the ~$12 limit, so the handoff's fallback was piloted. He chose (from 3 options) "Qwen3-14B-FP8 for triples and notes, plus cost trims, re-piloted". **The judge stays Qwen3-32B-FP8, unchanged.**

**New server:**
- `Qwen14` on the same app: `Qwen/Qwen3-14B-FP8`, revision `9a283b4a5efbc09ce247e0ae5b02b744739e525a`, 1× L40S.
- Same vLLM settings and non-thinking mode as the 32B; up to 128 requests at once; 16.3 GB weights; boot 130 s.

**Prompt v2 (the trims):**
- at most 10 triples (was 15), quotes ≤ 25 words (was 40);
- notes read ≤ 6,000 characters of section context (was 12,000), cut into **fixed windows** of the section instead of a window centred on each chunk. Sibling chunks then send the same prompt start, which vLLM's prefix cache reuses when chunks go in section order;
- 64 requests at once.

**Two sets:**
- the same 30 quality chunks;
- a **throughput set** of 120 consecutive chunks (27 whole sections, seeded, in section order: how a full run sends work; Park's 84, Khurana 29, Bardale 5, Dhingra 2). The projection comes from this set.

## Pilot 4: Qwen3-14B, prompt v2

| | 32B v1 (30) | 14B v2 quality (30) | 14B v2 throughput (120) |
|---|---:|---:|---:|
| JSON valid | 30/30 | 30/30 | 120/120 |
| Triples per chunk | 8.1 | 6.3 | 5.3 |
| Chunks with 0 triples | 7 | 7 | 48 |
| Chunks at the cap | 8 (of 15) | 7 (of 10) | 48 (of 10) |
| Quote word for word | **97.5%** | 93.7% | 91.3% |
| Output tokens per chunk | 680 | 464 | 397 |
| Output tok/s (all requests) | 239 | 439 | **1,027** |
| Notes: input tokens per chunk | 2,507 | 1,581 | 1,455 |
| Notes: words median / max | 39 / 57 | 40 / 58 | 42 / 68 |
| Notes starting "This chunk…" | 2 | 4 | 17 (14%) |

**Projection to all 12,591 chunks (throughput set, L40S):**

| | GPU hours | $ |
|---|---:|---:|
| KG triples | 1.35 | 2.64 |
| Notes | 0.80 | 1.56 |
| **Total** | **2.15** | **4.20** (was 31.74) |

(The 30-chunk quality set alone projects $10.44, because a small batch is dominated by its slowest request; section-ordered, steady load is the realistic case.)

**What the drop costs:**
- **Quotes 97.5% → ~92%.** Of the 67 bad quotes, 39 join two places with "..." (a prompt rule can forbid it); the other 28 are paraphrased or trimmed. Phase 8 rejects every bad quote anyway, so the price is ~8% fewer triples, not wrong ones.
- **Throughput set is all-or-nothing:** 48 chunks gave 0 triples (mostly Park's planning/statistics text with no entity in the schema) and 48 hit the 10 cap. The cap and the "..." rule are Phase 8 schema/prompt questions.
- **Notes:** 14% start with "This chunk": a prompt fix or a post-check in Phase 9.
- The 32B v1 and 14B v2 numbers differ in **both** model and prompt, so the drop can't be split between the two. That's fine for the decision (cost), noted for the paper.

## Outputs

- `results/phase7_pilot.json`: all settings, counts, rates, projections and container usage, no book text (committable).
- `data/llm/pilot_qwen.jsonl` (32B v1), `pilot_qwen_qwen14_v2.jsonl`, `pilot_gptoss.json`, `pilot_judge.json`: triples, notes, answers and scores (git-ignored: book text).
- Modal: app `mbbs-llm` (deployed, scaled to zero), volume `mbbs-llm`, secret `mbbs-llm-keys`.
- eval_harness: `metrics.py` cost change (uncommitted in that repo).

**The test split has never been run.**

## Budget rule for the full runs (his, 2026-11-29)

**Hard stop: $6 in total for KG triples (Phase 8) + contextual notes (Phase 9)**, replacing the earlier ~$12 limit. It covers re-pilots, boot/idle time and retries too. Each full run checks its real GPU cost after the first ~1,000 chunks and stops if the projected total would pass $6.
