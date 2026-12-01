# Phase 8: Knowledge graph (Neo4j)

**Goal:** a graph of the four books' facts, where every link points back to a citable chunk and page. Graph retrieval and its evaluation come later, in the pipeline phase (an agent tool, as in GraphRAG #7 → Agentic #8).

**Choices** (his, 2026-11-30, "go with your recommendations"):
- schema = the handoff's 10 entity types **+ Nutrient**, its 10 relations **+ RISK_FACTOR_FOR**;
- index and front-matter chunks skipped (320);
- at most 10 triples per chunk;
- auto-continue from re-pilot to full run if quotes ≥ 95% and KG ≤ $3.5;
- Neo4j: the existing `kg-neo4j` container with `Mbbs*` labels, other graphs untouched;
- merge list: accepted as proposed (after the same-words rule below).

Scripts: `kg/extract.py`, `kg/merge.py`, `kg/load_neo4j.py`, `kg/check.py`. Spend **$2.37** (Modal, L40S), inside the $3.5 KG share of the $6 hard stop.

## 1. Extraction (LLM layer)

| Setting | Value |
|---|---|
| Model | `Qwen/Qwen3-14B-FP8` @ `9a283b4a5efbc09ce247e0ae5b02b744739e525a`, vLLM 0.34.0, 1× L40S |
| Mode | non-thinking, temperature 0, JSON schema output (entity/relation enums), max 2,048 tokens |
| Prompt | v3 = v2 + quote rules |
| Load | 64 requests at once, chunks in reading (section) order |
| Input | 12,271 text + table chunks (tables as their plain body) |

**Prompt v3, the quote rules:**
- one continuous piece of the passage, copied as printed;
- never "...", never two places joined;
- usually one whole sentence, ≤ 40 words;
- one made-up good/bad example.

**Quote check in code**, against the passage the model read:
- **verbatim:** kept as is;
- **repaired:** found ignoring case, or one passage sentence matches with SequenceMatcher ratio ≥ 0.90. The quote is replaced by that real sentence, and the triple is kept and flagged;
- **rejected:** anything else, and every quote with "...". These triples are dropped.

Tested offline first on the Phase 7 v2 outputs: repair alone took valid quotes from 91.6% to 93.9%.

**Re-pilot (same 30 + 122 section-ordered chunks as Phase 7):** quotes valid after repair 98.4% / 97.7% (verbatim 97.8% / 96.5%); projected KG $2.91. Both auto-continue conditions were met.

**Full run:**
- 62.1 min, 3.3 chunks/s;
- 1 Modal 502 error, that chunk redone in a second `run` (resume);
- the cost guard at 1,000 chunks projected $1.85.

| Full run | |
|---|---:|
| JSON valid | 12,267 / 12,271 (4 hit max tokens) |
| Triples written | 68,069 |
| Quotes verbatim / repaired / rejected | 93.2% / 1.6% / 5.2% |
| **Triples kept (valid quote)** | **64,545** (94.8%), 5.26 per chunk |
| Rejected for "..." | 1,943 |
| Chunks with 0 kept triples | 3,228 |
| Chunks at the 10-triple cap | 4,137 |
| Tokens per chunk in / out | 734 / 415 |

On the whole corpus, valid quotes are 94.8%, below the re-pilot's ~98%. The pilot chunks were easier than the average chunk. Most rejects still join two places with "...".

## 2. Entity merging

**By code (applied):**
- NFKC, lowercase, dashes/quotes unified, outer punctuation stripped;
- plural → singular only when the singular is itself an entity;
- abbreviation → full name using Park's printed list plus "Full Name (ABBR)" patterns in all four books (881 unambiguous abbreviations). A merge needs the full name to already be an entity **of the same type**, after "MMR" (vaccine) resolved to "maternal mortality ratio" in a dry run.

| | |
|---|---:|
| Distinct names | 46,813 |
| After normalising | 41,578 |
| Plural merges | 1,384 |
| Abbreviation merges | 99 |
| Nodes after code merges | 40,391 |

**By bge similarity (bge-small cosine ≥ 0.93, same type; numbers must match; no negation mismatch):** 4,198 candidate pairs.
- A sample by cosine band showed similarity alone merges a **subtype into its parent**, even at ≥ 0.98, and more often below.
- So a pair is marked `y` only under the **same-words rule**: both names have the same words once spelling variants (haem/hem, oedema/edema…), punctuation, small words, plurals, word order and a dangling "(abbr" are ignored.
- Result: 797 `y`, 3,401 `n`.
- In a 25-pair sample of `y`, 1 was wrong ("east and south asia" → "south-east asia").
- He accepted the list as is. Applied: 752 names merged (some names sit in several pairs) → **39,639 entities**.

## 3. Neo4j

`kg-neo4j` (Neo4j 5.26.31 community), labels `Mbbs*`; a reload deletes only `Mbbs*` nodes. Load time 16 s.

| Nodes | | Relationships | |
|---|---:|---|---:|
| MbbsBook | 4 | CONTAINS (Book→Chapter→Section→Chunk) | 16,927 |
| MbbsChapter | 194 | NEXT (neighbouring chunks) | 12,587 |
| MbbsSection | 4,142 | MENTIONED_IN (entity→chunk) | 78,794 |
| MbbsChunk | 12,591 | 11 fact relations | 64,545 |
| MbbsEntity | 39,639 | | |

- **Fact relations:** AFFECTS 17,548, TREATS 8,979, PART_OF 8,737, CAUSES 7,927, SYMPTOM_OF 6,240, RISK_FACTOR_FOR 4,479, DIAGNOSED_BY 3,993, PREVENTS 2,878, COMPLICATION_OF 2,687, TRANSMITTED_BY 930, ANTIDOTE_FOR 147.
- Each relation edge holds its quote, chunk id, book id, dose and repaired flag. Chunk nodes hold ids, type, stamp and pages, not text: the pipeline reads text from Qdrant by `chunk_id`.
- **Triples by book:** Park's 29,954, Khurana 15,099, Dhingra 12,065, Bardale 7,427. 9,043 chunks have ≥ 1 triple.
- **Entities by type:** Sign/Symptom 8,372, Disease 7,413, Anatomy 7,123, Procedure 6,599, Programme/Act/Org 3,519, Test 2,100, Drug 1,823, Organism 1,291, Poison 657, Nutrient 394, Vaccine 348. **2,403 entities appear in 2+ books.**

## 4. Checks

| Check | Result |
|---|---|
| Counts add up | relation edges = kept triples (64,545); CONTAINS = chapters + sections + chunks |
| Quotes valid | 94.8% kept (93.2% verbatim + 1.6% repaired) |
| 20 random approved merges | **20/20 correct** |
| 30 random triples by eye | **12/30 usable** (see below) |
| TUNE evidence parts in a chunk with ≥ 1 triple | **56/69 (81%)**: sim 12/15, ex 7/9, tab 7/9, fig 4/5, mp 15/19, xb 11/12 |
| TUNE cross-book pairs linked by a shared entity | **2/6** |

**The 30 triples by eye** (seed 20261130):

| Verdict | n |
|---|---:|
| Correct | 8 |
| Usable but loose | 4 |
| Direction reversed (test/disease in DIAGNOSED_BY, part/whole in PART_OF, cause/effect) | 5 |
| Wrong relation (a symptom written as CAUSES; AFFECTS/TREATS used for non-medical links) | 8 |
| Junk entity or self-loop | 4 |
| Quote too short to show the fact (a bare list item) | 1 |

## What this means

*(Written before verification, section 5; after it, used facts are ~82% correct by eye, up from ~40%.)*

- **Quote faithfulness ≠ triple correctness.** The quotes are real text from the right chunk, but the 14B model often gets the relation or its direction wrong (~60% of the sample). The relation labels are noisy.
- **The reliable part is entity → chunk.** Every entity really occurs in its quoted chunk, so `MENTIONED_IN` is a sound index from a medical term to citable chunks, and 2,403 entities bridge two or more books.
- **Advice for the pipeline phase:** use the graph to find chunks (entity → MENTIONED_IN → chunk, neighbours via shared entities), and treat relation type and direction as hints, not facts. The answer is always grounded in the chunk text, never in a triple.
- **Cross-book:** only 2/6 tune xb pairs share an entity in their evidence chunks, so the graph alone won't close Phase 6's cross-book gap. Query decomposition / multi-query stays needed.
- Whether the 32B gets relations right more often was not measured (its Phase 7 sample also had weak triples). It projected ~$19 for KG alone, so re-extracting with it is outside the $6 limit anyway.

## 5. Fact verification with the 32B (Phase 8b, 2026-12-01)

**Why:** 12/30 usable relations was too low. His choice: a second, bigger model checks every fact; budget raised from a $6 to a **$10 hard stop** for KG + notes. Script: `kg/verify.py`.

**Checker:** `Qwen/Qwen3-32B-FP8` @ `aa55da1ecc13d006e8b8e4f54579b1ea8c3db2df` (the fixed judge), 1× L40S, non-thinking, temperature 0, JSON schema, 64 requests at once. One request per chunk: the passage + its numbered facts.

**Two pilots on the same facts** (39 chunks / 301 facts with the 30 old eye-check facts, + 120 section-ordered chunks / 821 facts for speed):

| Version | Answer per fact | Agrees with blind labels (old 30) | Used facts correct (80 read by eye) | Projected full run |
|---|---|---|---:|---:|
| v1 | `{n, rel, swap}` | 20/30 | 69% (34/49) | $4.09 |
| v2 | one string from a fixed list: "A REL B", "B REL A" or "NONE" | 23/30 | 62% (38/61) | $2.60 |
| v2 + type rules (offline) | | | **73% (38/52)** | $2.60 |

- The blind labels for the old 30 were written to `data/kg/eye_labels_v1.json` before any model ran.
- v1's `swap` flag confused the model: it swapped facts that were already right and dropped reversed ones.
- v2 fixed the reversed facts (5/5 of the old ones) but made new wrong swaps and kept junk entities.
- Three junk-word examples copied from the eye sample were removed from the v2 prompt before it ran, so the test isn't flattered.

**Type rules (free, code):** each relation must connect the right kinds of things. The allowed head/tail types come from the prompt's own definitions; for example AFFECTS must end on Anatomy and DIAGNOSED_BY on a Test, Sign or Procedure. If only the swapped fact fits, it is swapped; otherwise it is rejected.

**Full run (v2 + type rules):**
- 9,040 chunks in 80.7 min, 0 request errors;
- 43 chunks hit the 800-token cap, so their 390 facts are flagged `model-error` and not used;
- cost guard at 1,000 chunks projected $2.70.

| Verdict | Facts | |
|---|---:|---|
| kept (correct as written) | 25,691 | 39.8% |
| fixed | 11,073 | 17.2% (9,675 swap only, 655 relabel, 743 both) |
| rejected (flagged, not deleted) | 27,781 | 43.0% (by the model 19,477; type rule 7,755; model error 390; self-loop 159) |
| **used = kept + fixed** | **36,764** | **57%** |

**Accuracy on a fresh sample:** 50 random used facts, none from the pilot chunks, seed 20261203.
- **41/50 = 82%** correct or usable (one reader; with n = 50 the true value could be roughly 70–90%). Before verification it was 12/30 = 40%.
- The 9 wrong: 3 broken or vague entity names ("severe o", "pirin", "Disease"), 5 wrong relation or direction (synonym or boundary written as PART_OF, a complication of the treatment written as one of the disease), 1 not checkable from its quote.
- 20 random rejected facts: 16 rightly rejected; 4 good facts lost, all to the type rule because the extractor had given an entity the wrong type.

**Neo4j reload:**
- kept and fixed facts are typed relation edges in their corrected direction, with `verdict`, `orig_relation` and `orig_head` on the edge;
- rejected facts are `REJECTED_FACT` edges (original direction, `orig_relation`, `reason`), so a TREATS/CAUSES/… query never returns them;
- load check: fact edges 36,764 = kept + fixed; REJECTED_FACT 27,781 = rejected; 0 fact edges with any other verdict.

**Cost:** pilots $0.16 + $0.11; full run $2.69 (own log). Phase 8b total **$2.96**.

## Problems and fixes

| Problem | Fix |
|---|---|
| bge similarity merged subtypes into parents ("primary glaucoma" → "primary open angle glaucoma") | Default `y` only under the same-words rule; everything else `n` |
| "MMR" (vaccine) would merge into "maternal mortality ratio" | Abbreviation merge needs a full-name entity of the same type |
| One-off test rescanned all chunks per name (slow) | `abbreviations()` cached |
| 1 chunk failed with Modal 502 | Resumable run: second `run` redid only that chunk |

## Known limits

- Relation labels are noisy (12/30 usable by eye; n = 30, one reader).
- 3,228 chunks gave no kept triple (much of Park's planning/statistics text has no entity in the schema); 4,137 hit the 10-triple cap, so dense chunks lose facts.
- 5.2% of triples were dropped for bad quotes.
- The `y` merges include rare wrong pairs (1/25 in the sample).
- Labels inside diagrams aren't in the text, so they aren't in the graph.

## Cost

| Item | $ |
|---|---:|
| Qwen3-14B L40S container (alive 4,289 s: re-pilot + full run + 1-chunk redo) | 2.32 (own log) / 2.37 (Modal billing, incl. CPU/RAM) |
| **Phase 8 extraction** | **2.37** |
| Phase 8b verification: 2 pilots + full run (32B, own log) | 2.96 |
| **Phase 8 total** | **5.33** |

**Hard stop:** first $6 for KG + notes, raised by him to **$10** for the verification. KG used $5.33, so **about $4.67 is left for Phase 9 notes** (projected ~$1.6 + overheads).

## Outputs

- **Neo4j** (`kg-neo4j`): the `Mbbs*` graph.
- **`data/kg/`** (git-ignored, book text):
  - `raw_v3.jsonl`: every model answer;
  - `triples.jsonl`, `entities.json`;
  - `merge_candidates.csv`, `merge_report.json`, `neo4j_report.json`, `check.json`;
  - `eye_check.md`, `merge_check.md`, `pilot_v3.jsonl`.
- **`results/phase8_kg.json`:** settings, pilot, run, full-run and graph statistics, no book text (committable).

**The test split has never been run.**
