# Phase 13: LangGraph agent (in progress)

**Goal:** turn the Phase 10–12 pipeline into a LangGraph agent. In his words: "a langgraph agentic architecture
where this retrieval would be a tool, considering the user intent and then routing accordingly for valid and invalid
questions and also for better user clarification for vague queries".

**Status (2026-12-07):** the architecture is built and pushed (dca2da7). Step 1 (query refinement test) is done and
refinement was dropped. The router was changed after a first router test (v1). The new router (v2) and the full
agent have **not been run yet**. The test split was not run.

**His choices** (2026-12-05):
- fixed graph edges; the LLM makes only small strict-JSON choices;
- the retrieval, answer and CRAG code from Phases 10–12 is reused as a tool and nodes, not rewritten;
- every agent step and decision is logged;
- a vague question gets 1 to 3 clarifying questions, each multiselect, with 2 to 4 options plus "Other";
- the clarifier sees the notes of the top 15 matching chunks (he first wrote "15k"; the whole collection is only
  12,591 chunks, so 15 was agreed);
- few-shot examples for the router and the clarifier;
- query refinement (1 question → subqueries) tested first, then **dropped** after the results (step 1);
- router v2: the router reads the books' chapter titles; it refuses only messages completely outside the books;
  anything unsure goes to a clarifying question; still unclear after one clarification → refuse;
- Qwen3-32B plays the student in the eval (answers the clarifying questions) and stays the fixed judge;
- conversation memory (follow-up questions) later;
- a **$2 hard stop** for the phase.

Models: gpt-oss-20b (L4) for everything inside the agent: router, clarifier, merge, reranker, answers, CRAG. Qwen3-32B
(L40S) is used only on the eval side (judge, pretend student), never inside the agent.

## 1. Step 1: does query refinement help retrieval?

**Idea (his):** when a question is in scope, refine it into subqueries before searching.

**Test:** retrieval only, no answers, no judge. 67 answerable TUNE questions (60 tune + 21 crag_tune, minus the 14
no-answer ones). Four variants, all reranked in one run so reranker noise can't fake a difference:

| Variant | What is searched |
|---|---|
| orig | the question only (the Phase 10 pipeline) |
| orig+1 | the question + 1 refined query |
| orig+upto3 | the question + 1 to 3 refined queries (the model decides) |
| orig+3 | the question + exactly 3 refined queries |

- **Refiner:** gpt-oss-20b, one JSON call; each query has a book (or "any"); prompt written once, not tuned.
- **Search:** each refined query gets the Phase 10 lists (dense + BM25 + SPLADE + graph), filtered to its book, depth 50.
- **Fuse:** RRF over the per-query lists (the original question = one vote, each refined query = one vote); top 20 +
  the original's graph top 3 = a pool of 23, the same size as Phase 10.
- **Rerank:** the Phase 10 reranker, unchanged, always against the original question.

Script: `agent/subquery_test.py`.

### Results

| | recall@5 | MRR | Evidence in pool | Cross-book, both books in top 5 | recall@5 better / worse than orig |
|---|---|---|---|---|---|
| **orig** | **0.963** | **0.899** | **0.978** | **0.83** | — |
| orig+1 | 0.933 | 0.889 | 0.948 | 0.67 | 1 / 5 |
| orig+upto3 | 0.933 | 0.851 | 0.955 | 0.58 | 2 / 6 |
| orig+3 | 0.903 | 0.853 | 0.925 | 0.75 | 1 / 6 |

- Simple, exact-term, table, figure, multi-part and reworded questions: 1.00 for every variant, except orig+3 (simple
  0.93, reworded 0.88).
- Every loss is a cross-book question.
- "Up to 3" used 1.64 refined queries per question on average.

**Why refinement lost:** the refiner sends both halves of a two-book question to **one** book (xb-04, xb-06 and xb-10
all routed to a single book). Each book-filtered list gets an equal vote in RRF, so two votes for the wrong book
outvote the original question and push the other book's evidence out of the pool. When it routes right, it helps
(orig+upto3 fixed xb-03). The same weakness was seen in the Phase 12b rewriter.

The TUNE questions also reuse the books' own wording, so the original question is already a strong search, and
refinement has little to add on this set.

**Decision (his):** drop refinement; keep the single search. Refinement still exists where it already proved itself:
the CRAG round on "I don't know".

**Run details:** 201/201 refine replies in valid JSON; 266/268 reranks in valid JSON (2 cut at max tokens → RRF
order). Walls: refine 45 s, pools 17 s, reranks 418 s (32 at a time).

## 2. The architecture (built)

```
START → router ─┬─ chat ──────────────────→ greet ──→ END            (fixed text)
                ├─ completely outside ─────→ refuse ─→ END            (fixed text)
                ├─ in_scope ───────────────→ retrieve (tool) → answer ─┬─ answered → END
                │                                                      └─ "I don't know" → crag → END
                └─ vague / unsure ─────────→ peek → clarify → ask_user (interrupt) → merge → router (2nd time)
                     2nd time:  in_scope → retrieve …   |   vague or out of scope → refuse ("still unclear") → END
```

| Node | What it does |
|---|---|
| router | gpt-oss, one JSON call {intent, reason}; reads the chapter titles of all four books (194, from the chunks file at run time) |
| greet | fixed greeting naming the four books |
| refuse | fixed refusal; after a failed clarification, a fixed "still couldn't match your question" text |
| retrieve | the `search_textbooks` tool = `retrieval/retrieve.py` (hybrid + graph, RRF, gpt-oss reranker, top 5) |
| answer | `answer/answer.py` answer_one (2–6 sentences, [n] citations, or the exact no-answer line) |
| crag | one corrective round, the Phase 12b steps (rewrite → book-filtered searches → kept top 5 + new → rerank), then answer again |
| peek | hybrid top 15 chunks + their Phase 9 notes (no LLM, no rerank) |
| clarify | gpt-oss JSON: 1–3 questions, 2–4 options each; code enforces the rules, makes each question multiselect and adds "Other" |
| ask_user | LangGraph `interrupt()`: the graph pauses (InMemorySaver checkpoint) until the user's picks come back |
| merge | gpt-oss writes one clear question from the first message + the picks → back to the router once |

**Logging:** every node logs each action and decision twice:
- to a JSONL trace (`agent/tracelog.py`): node, action, decision, reason, chunk ids, timings, tokens;
- to the state's `steps` list, returned to the caller (terminal chat, eval, later the API).

Traces hold questions and chunk ids (no book text) and live in git-ignored `data/agent/traces/`.

**Local search** (Qdrant + fastembed + Neo4j, ~64 ms) runs under one lock; LLM calls are outside it, so many
questions still run at the same time.

**Few-shot examples** (`agent/prompts.py`): 11 router examples, 2 clarifier examples. Written before the intent
golden set, on topics that no TUNE or intent question uses. The clarifier examples' notes are written by hand, not
copied from the books.

## 3. Router v1 test and the change to v2

**Intent golden set** (`data/golden/golden_mbbs_intent_tune_v1.jsonl`, 40, git-ignored, written once):
- **12 vague:** a topic alone, no topic, or a pointer. Each points to a TUNE question as what the student really
  meant, so its checked reference answer can be reused.
- **12 out of scope:** 6 not medical, plus 6 medical outside the books. For the medical ones, the key terms (e.g.
  knee replacement, Gleason score, insulin pump) were checked absent from all 12,591 chunks.
- **8 chat** and **8 in scope but casually worded**.

**Router v1 test** (router alone, with vs without few-shots, 81 earlier TUNE questions + the 40). The 81 are all real
questions on the books' topics, so any intent other than in_scope is a **false block**.

| Router v1 | False blocks on 81 | Intent accuracy on 40 | vague | out of scope | chat | in scope |
|---|---|---|---|---|---|---|
| zero-shot | 13 | 0.775 | 0.33 | 0.92 | 1.00 | 1.00 |
| few-shot | 11 | 0.825 | 0.50 | 1.00 | 0.88 | 1.00 |

**What went wrong:**
1. **It turned away real questions.** Router v1 knew each book only from a one-line description, so it guessed what
   the books cover, too narrowly. All 11 false blocks were "out of scope" calls on covered topics: obstetric
   changes, the ILO, storm safety, water disinfection, mental illness, cannabis, insecticides. Park's has chapters on
   occupational health, disasters, environment and mental health; Bardale has chapters on pregnancy, drug abuse and
   pesticides. 4 of the 11 are no-answer questions (declined either way); **7 were answerable**.
2. **It rarely asked back.** For a topic alone ("ligature mark", "laryngectomy") it reasoned "this topic is covered,
   so search it", so only half of the vague messages got a clarifying question.

**Router v2** (his decision, 2026-12-05; general fixes, not aimed at particular questions):
- the router prompt lists the four books' **chapter titles** (194);
- **out_of_scope only when completely outside:** not medical at all, or a medical topic that clearly matches no
  chapter. "If in any doubt, do not choose out_of_scope";
- **unsure → vague** (ask back), and a topic alone with no question is **always** vague;
- **still vague or out of scope after one clarification → refuse**, with a fixed "still couldn't match your
  question" text (before: it searched anyway);
- one few-shot example added for "medical but unsure → ask back".

Router v2 has **not been run**. The v1 numbers above are kept as the record.

## 4. Eval plan for what's left (decided, not run)

Script: `agent/eval_agent.py` (modes router_ab | smoke | tune). TUNE only.

1. **Router v2 test** (~$0.05): false blocks on the 81, intent accuracy on the 40, with vs without few-shots.
   The winning rule was fixed before any run: fewer false blocks on the 81; if equal, higher intent accuracy on the
   40; if still equal, zero-shot.
2. **Smoke** (~$0.15): one message per path through the whole graph.
3. **Full TUNE run** (~$0.50):
   - the 40 run through the whole graph. For a vague message, Qwen3-32B plays the student: it knows the real
     question, picks the matching options (or a short "Other"), and never pastes the question;
   - the final answers are judged by Qwen3-32B with the Phase 11 GRADE prompt against the real question's
     reference;
   - chat and refusal replies are checked by code (fixed texts);
   - the 81: the pipeline after the router is unchanged, so a question the router sends to search keeps its saved
     Phase 12b score (no re-run); a blocked answerable question scores 0.
4. **Report** in this log, then commit when he says.

**Open:** under router v2, a medical question outside the books may go to a clarifying question first and then be
refused. My suggestion: count it as correct as long as it ends in a refusal. He has not decided yet.

## Cost

| Item | USD |
|---|---|
| Step 1 smoke (3 questions, gpt-oss L4 cold start) | 0.042 |
| Step 1 tune (67 questions × 4 variants) | 0.127 |
| Router v1 test (242 router calls) | 0.050 |
| **Phase 13 so far** | **0.219** (hard stop $2) |

Read from the Modal lifecycle logs (`answer.gpu_spent` from the phase start). The step 1 tune row includes the
container kept warm from the smoke run. Every container was stopped by code at the end of its step.

## Known limits

- Step 1 used 67 questions, 12 of them cross-book. One question is 0.015 of recall@5.
- TUNE questions reuse the books' wording, so they favour the plain search. Real student questions may be worded
  differently, so the refinement result may not hold for them.
- The intent set is small (40) and written by me: 12 vague, 12 out of scope, 8 chat, 8 casual in scope.
- Router v1 was measured on 81 + 40; the 81 were then used to see what went wrong, and router v2 was written after
  seeing them. When v2 is run, its false-block number is partly a tuned number. The test split stays untouched for
  an unbiased check.

## How to run

Qdrant (`qdrant`) and Neo4j (`kg-neo4j`) Docker containers must be up. The keys are read from the git-ignored
`.env`. Every command that boots a GPU checks the $2 hard stop first and stops its containers at the end.

```
uv run agent/graph.py                    # print the graph as Mermaid (no LLM, no GPU)
uv run agent/subquery_test.py smoke      # step 1 on 3 questions (gpt-oss, L4)
uv run agent/subquery_test.py tune       # step 1 on 67 questions
uv run agent/eval_agent.py router_ab     # router with vs without few-shots (gpt-oss)
uv run agent/eval_agent.py smoke         # one message per path through the whole graph (gpt-oss + Qwen)
uv run agent/eval_agent.py tune          # the 40 intent questions end to end + the 81 scored (gpt-oss + Qwen)
```

## Outputs

**Code** (committed):
- `agent/graph.py` (+ `graph.mmd`);
- `agent/tools.py`, `agent/prompts.py`, `agent/tracelog.py`;
- `agent/subquery_test.py`, `agent/eval_agent.py`;
- `langgraph` 1.2.24 added with `uv add`.

**Results** (committed): `results/phase13_agent_tune.json` holds settings, metrics, per-question scores and intents,
and cost. It contains ids only, no text.

**Git-ignored:**
- `data/golden/golden_mbbs_intent_tune_v1.jsonl`;
- `data/agent/traces/step1_smoke.*`, `step1_tune.*` and `router_ab.jsonl` (questions, queries, router reasons,
  chunk ids).
