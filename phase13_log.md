# Phase 13: LangGraph agent (done: TUNE, memory, final test)

**Goal:** turn the Phase 10–12 pipeline into a LangGraph agent. In his words: "a langgraph agentic architecture
where this retrieval would be a tool, considering the user intent and then routing accordingly for valid and invalid
questions and also for better user clarification for vague queries".

**Status (2026-12-13):**
- The architecture is built and evaluated on TUNE.
- Router v3 (intent only), the merge fix and the short-message gate are in.
- Conversation memory is built and tested (section 7).
- **The test split was run once, on his explicit go, after the agent logic was frozen: 0.963** (section 8).
- The terminal chat was skipped (his call): he will test the agent in the UI.
- Spend: $1.67 of the $2 hard stop.

**His choices:**
- fixed graph edges; the LLM makes only small strict-JSON choices;
- the retrieval, answer and CRAG code from Phases 10–12 is reused as a tool and nodes, not rewritten;
- every agent step and decision is logged;
- a vague question gets 1 to 3 clarifying questions, each multiselect, with 2 to 4 options plus "Other";
- the clarifier sees the notes of the top 15 matching chunks (he first wrote "15k"; the whole collection is only
  12,591 chunks, so 15 was agreed);
- few-shot examples for the router and the clarifier (the router test then picked zero-shot);
- query refinement (1 question → subqueries) was tested first, then **dropped** after the results (step 1);
- still unclear after one clarification → refuse;
- an out-of-scope message that gets a clarifying question first and is then refused **counts as correct**
  (2026-12-13);
- **router v3** (2026-12-13): the router judges intent only, never what the books cover (section 3);
- **merge fix** (2026-12-13): the merged question is written as the student asking (section 5);
- **short-message gate** (2026-12-13): a short message with no question is always asked back (section 6);
- Qwen3-32B plays the student in the eval (answers the clarifying questions) and stays the fixed judge;
- **conversation memory** (2026-12-13): a separate rewrite step that uses the chat history, with a yes/no on
  whether the message depends on it (section 7);
- a **$2 hard stop** for the phase.

**Models:**
- gpt-oss-20b (L4) does everything inside the agent: router, clarifier, merge, reranker, answers and CRAG.
- Qwen3-32B (L40S) is used only on the eval side (judge and pretend student), never inside the agent.

## 1. Step 1: does query refinement help retrieval?

**Idea (his):** when a question is in scope, refine it into subqueries before searching.

**Test:** retrieval only, with no answers and no judge, on 67 answerable TUNE questions (the 81 from tune 60 +
crag_tune 21, minus the 14 no-answer ones). Four variants, all reranked in one run so reranker noise can't fake a
difference:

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

| | recall@5 | MRR | Evidence in pool | Cross-book, both books in top 5 | recall@5 better / worse than orig |
|---|---|---|---|---|---|
| **orig** | **0.963** | **0.899** | **0.978** | **0.83** | — |
| orig+1 | 0.933 | 0.889 | 0.948 | 0.67 | 1 / 5 |
| orig+upto3 | 0.933 | 0.851 | 0.955 | 0.58 | 2 / 6 |
| orig+3 | 0.903 | 0.853 | 0.925 | 0.75 | 1 / 6 |

Every loss is a cross-book question.

**Why refinement lost:**
- The refiner sends both halves of a two-book question to **one** book; xb-04, xb-06 and xb-10 all went to a single book.
- Each book-filtered list gets an equal vote in RRF. Two votes for the wrong book outvote the original question and
  push the other book's evidence out of the pool.

**Decision (his):** drop refinement and keep the single search. Refinement stays only where it already proved
itself: the CRAG round on "I don't know".

## 2. The architecture

```
START → router ─┬─ chat ───────────────────→ greet ──→ END            (fixed text)
                ├─ not medical at all ──────→ refuse ─→ END            (fixed text)
                ├─ in_scope ────────────────→ retrieve (tool) → answer ─┬─ answered → END
                │                                                       └─ "I don't know" → crag → END
                └─ vague (or short, no "?") → peek → clarify → ask_user (interrupt) → merge → router (2nd time)
                     2nd time:  in_scope → retrieve …   |   vague or out of scope → refuse ("still unclear") → END
```

| Node | What it does |
|---|---|
| router | gpt-oss, one JSON call {intent, reason}, zero-shot; judges intent only (v3). A code gate then turns a short message with no question into vague |
| greet | fixed greeting naming the four books |
| refuse | fixed refusal; after a failed clarification, a fixed "still couldn't match your question" text |
| retrieve | the `search_textbooks` tool = `retrieval/retrieve.py` (hybrid + graph, RRF, gpt-oss reranker, top 5) |
| answer | `answer/answer.py` answer_one (2–6 sentences, [n] citations, or the exact no-answer line) |
| crag | one corrective round, the Phase 12b steps (rewrite → book-filtered searches → kept top 5 + new → rerank), then answer again |
| peek | hybrid top 15 chunks + their Phase 9 notes (no LLM, no rerank) |
| clarify | gpt-oss JSON: 1–3 questions, 2–4 options each; code enforces the rules, makes each question multiselect and adds "Other" |
| ask_user | LangGraph `interrupt()`: the graph pauses (InMemorySaver checkpoint) until the user's picks come back |
| merge | gpt-oss writes one question, as the student, from the first message + the picks (1 example) → back to the router once |

**A medical question the books don't cover** goes to search. The answer step says "I don't know", the CRAG round
tries once more, and the final "I don't know" is the refusal.

**Logging:** every node logs each action and decision twice:
- to a JSONL trace (`agent/tracelog.py`): node, action, decision, reason, overrides, chunk ids, timings, tokens;
- to the state's `steps` list, returned to the caller.

Traces live in git-ignored `data/agent/traces/`.

**Local search** (Qdrant + fastembed + Neo4j, ~64 ms) runs under one lock. LLM calls run outside the lock, so many
questions still run at the same time.

## 3. The router: v1 → v2 → v3

**Intent golden set** (`data/golden/golden_mbbs_intent_tune_v1.jsonl`, 40, git-ignored, written once):
- **12 vague:** a topic alone, no topic, or a pointer. Each points to a TUNE question as what the student really
  meant, so its checked reference answer can be reused.
- **12 out of scope:** 6 not medical, plus 6 medical outside the books. For the medical ones, the key terms (e.g.
  knee replacement, Gleason score, insulin pump) were checked absent from all 12,591 chunks.
- **8 chat** and **8 in scope but casually worded**.

**False block:** the 81 earlier TUNE questions are all real questions on the books' topics. Any intent other than
in_scope sends one away.

| Router (better of zero-/few-shot) | False blocks on 81 | Vague caught (of 12) | Out of scope ok (of 12) | Chat (of 8) | In scope (of 8) |
|---|---|---|---|---|---|
| v1: one line per book | 11 | 6 | 12 | 7 | 8 |
| v2: + chapter titles, "refuse only if completely outside" | 16 | 5 | 11 | 8 | 8 |
| **v3: intent only** | **2** | **11** | **12** | **8** | **8** |

**v1 → v2 (his decision, 2026-12-05):**
- v1 guessed what the books cover from one line per book, and guessed too narrowly.
- So v2 listed all 194 chapter titles and refused only when a message was completely outside them.
- It got **worse**. The router compared each question with the titles, and when no title matched word for word it
  said "not covered". Examples it refused: the stab-wound "fish-tail", uterus weight after delivery, burn slough and
  Wallenberg syndrome, all of which are in the books.

**v2 → v3 (his OK, 2026-12-13):** the router was doing two jobs:
- **intent:** what kind of message this is. It was good at this.
- **coverage:** are the books likely to have the answer? It can't judge this from titles.

v3 keeps only the intent job:
- "out of scope" now means **nothing medical at all**;
- every medical question goes to search, and the books step's "I don't know" handles what the books lack;
- the chapter titles were removed.

The few-shot examples were updated to match (12, on topics no TUNE or intent question uses).

**v3 router test** (rule fixed before the run: fewer false blocks on 81 > higher intent accuracy on 40 > zero-shot):

| v3 | False blocks on 81 | Intent accuracy on 40 |
|---|---|---|
| **zero-shot (winner)** | **2** | **0.975** |
| few-shot | 4 | 0.950 |

How intent accuracy counts out-of-scope messages:
- A non-medical message sent to clarification counts as correct (his decision).
- A medical-outside message counts as correct if it goes to search, is refused, or is asked back, since all three end
  in a refusal.

The 2 remaining false blocks:
- the ILO question ("not medical"): it is answerable, from Park's occupational health;
- the Bharatiya Nyaya Sanhita murder section ("legal"): a no-answer question, so it is declined either way.

## 4. Full TUNE run (router v3, before the merge fix)

The 40 intent messages go through the whole graph, 32 at a time. For a vague message, Qwen3-32B plays the student:
it knows the real question, picks the matching options (or a short "Other"), and never pastes the question. The
final answers are judged by Qwen3-32B with the Phase 11 GRADE prompt against the real question's reference. Chat
and refusal replies are checked by code (fixed texts).

| What | Result |
|---|---|
| Chat → greeting | 8/8 |
| Not medical → refused | 6/6 |
| Medical outside the books → ended in "I don't know" (search → answer → CRAG → still "I don't know") | 6/6 |
| Casually worded in-scope → answered | 8/8 |
| Vague → asked back | 10/12 |
| Clarifying questions kept the rules (1–3 questions, 2–4 options, multiselect, Other) | 10/10 |
| Vague → final answer correct | 0.54 |
| The 81 earlier questions | **0.963** (pipeline alone 0.975) |

On the 81 questions, the pipeline after the router is unchanged, so a question sent to search keeps its saved
Phase 12b score. A blocked answerable question scores 0. The gap to 0.975 is the ILO false block only. On the 60
TUNE questions alone the agent scores 0.967.

The smoke run (one message per path, then CRAG on a no-answer question) passed every path first.

## 5. The merge fix

**Problem:** the merge step often wrote a question back to the student instead of the student's question. For
example, for "egg allergy" with "Vaccination precautions" picked, it wrote "What specific vaccination precautions
would you like to know about for someone with an egg allergy?". That sentence then went to search and to the answer
model.

**Fix:**
- the merge prompt now says to write the question as the student asking the textbook ("no 'would you like'");
- one example was added, on a topic no TUNE question uses.

**Result** (only the 12 vague messages re-run, since no other message reaches merge):
- every merged question now reads as the student's, e.g. "What precautions should be taken during vaccination for a
  patient with an egg allergy?";
- vague correctness went from 0.54 to 0.58.

## 6. The short-message gate

**His question:** should there be a stricter condition before a message goes straight to search? Three signals were
checked for free (local search only, no LLM, no GPU) with `agent/clarify_gate_check.py`:

| Rule: ask back when… | Real questions sent to clarify (of 81) | Vague caught (of 12) |
|---|---|---|
| **4 words or fewer, no question word, no "?"** | **0** | **10** |
| peek top 15 spread over ≥ 8 chapters | 8 | 1 |
| peek top 15 spread over ≥ 6 chapters | 36 | 6 |
| top dense similarity < 0.75 | 24 | 5 |
| top dense similarity < 0.85 | 74 | 12 |

**Why similarity and spread fail:**
- Similarity measures whether the books contain the topic, not whether the question is clear. Real and vague
  messages score alike (median top cosine 0.78 vs 0.77).
- Real questions are as spread across chapters as vague ones.

**Built:** the short rule, in code, right after the router. It only applies when the router said in_scope, because
greetings are short too. The 2 vague messages it misses contain a question word ("how long is the treatment?",
"and when does it fall off?"); the router catches those itself.

**Result** (12 vague messages re-run):

| Vague, 12 messages | Asked back | Correct |
|---|---|---|
| full TUNE run (before the merge fix) | 10 | 0.54 |
| + merge fix | 9 | 0.58 |
| **+ short gate** | **12** | **0.46** |

The gate now asks back on all 12. The 3 messages it newly caught scored the same as when they went straight to
search ("angle closure attack" 0.5, "sulabh shauchalaya" 1.0, "asphyxiant gases" 0.5).

**The drop from 0.58 to 0.46 is run-to-run noise, not the gate.** It comes from 2 items the gate did not touch:
- "ligature mark" got the **same merged question word for word** and went from 1.0 to 0.5;
- "egg allergy" got an almost identical question and went from 1.0 to 0.0.

The answer and judge steps on the GPU servers vary slightly between runs, even at temperature 0. On 12 messages, one
item flipping moves the mean by about 0.08. Vague correctness is about **0.5 ± 0.1**.

**What limits vague answers:** one round of broad options (causes / diagnosis / treatment) can't recover a very
narrow real question. Examples:
- "why is biopsy avoided in angiofibroma?" becomes only "diagnostic methods for angiofibroma";
- for "disadvantages of conventional hearing aids", no offered option matched.

## 7. Conversation memory

**His choice:** a separate step that rewrites the question using the chat history. The router was left untouched,
so its measured numbers stand.

**Why a rewrite is needed at all:** the LLM steps could read a conversation, but search can't. It only matches
words, so "why is biopsy avoided in it?" would find biopsy chunks for any disease.

**How it works:**
- **rewrite** (first node):
  - First message of a conversation: skipped, with no LLM call.
  - Later messages: gpt-oss reads the last 3 turns as real user → assistant → user turns and returns
    {depends_on_history, question}.
  - A follow-up becomes one standalone question naming the topic. If it says "no", the code keeps exactly what the
    user typed.
- **remember** (last node): saves {user message, question worked on, reply cut to 600 chars} and keeps the last 3.
- **One conversation = one thread id.** Each new message resets the per-turn fields but keeps the history.
- The router, gate, clarify, search, answer and CRAG all work on the rewritten question. The answer model sees only
  that question plus the chunks, never the chat.
- Four short examples in the prompt, on topics no TUNE question uses.

**Test** (`golden_mbbs_memory_tune_v1`, 10 two-turn conversations, git-ignored, written before the run):
- 7 follow-ups ("it", "its", "and where…");
- 3 topic switches, where turn 2 is a TUNE question word for word. One is deliberately close: "What is glaucoma?" →
  the anterior chamber depth question.

Turn 2 points to a TUNE question, so it is judged against its checked reference.

| | Result |
|---|---|
| Follow-ups recognised (depends = yes) | 7/7 |
| Follow-ups answered correctly | 1.0 |
| Topic switches with the question left unchanged | 3/3 |
| Topic switches answered correctly | 0.83 |

**Example rewrites:**
- "what are the indications for it?" → "What are the indications for a permanent tarsorrhaphy?"
- "and where may soot particles be seen?" → "Where may soot particles be seen in a burn death?"

**On the close switch** (glaucoma → anterior chamber), the step said "depends = yes" but returned the question
word for word, so the search was not changed. Its 0.5 score is the same partial miss this question (fig-kh-01) had
in Phase 11.

**Not re-run:** the 81 single questions. A first message has no history, so the rewrite step makes no call.

**Storage:** in memory for now (lost on restart); switch to a saved store (e.g. SQLite) with the UI/API.

## 8. Final test (the test split, once)

**When:** run on his explicit go (2026-12-13), after the agent logic was frozen: router v3, gate, merge fix and
memory. Nothing was changed after seeing these numbers.

**What:**
- `golden_mbbs_test_v1`: 40 questions, 35 answerable and 5 no-answer. No earlier MBBS phase had run it.
- Each question goes through the whole agent as a fresh conversation.
- Scored like Phase 11:
  - a no-answer question is correct if the agent declines (router refusal or "I don't know");
  - an answerable question that is declined or blocked scores 0;
  - otherwise Qwen3-32B grades it with the GRADE prompt.
- Correctness only, no RAGAS metrics.

| | TEST (40) | TUNE (for reference) |
|---|---|---|
| **Correctness** | **0.963** | 0.963 (81) / 0.967 (60) |
| Answerable | 0.957 (35) | |
| No-answer declined | 5/5 | |
| False refusal (answerable declined) | 1/35 | |

By category:

| simple | exact-term | table | multi-part | cross-book | figure | no-answer |
|---|---|---|---|---|---|---|
| 0.90 | 1.0 | 1.0 | 1.0 | 0.875 | 1.0 | 1.0 |

**The 2 misses:**
- **sim-pk-04** ("In a bar chart, what does the length of each bar show?"): the router refused it as "not medical",
  but it's from Park's statistics chapter. It's the same kind of slip as the ILO question on TUNE: a
  medical-subject question that doesn't sound medical.
- **xb-02** (methanol fatal dose and metabolites from Bardale + the eye condition from Khurana): 0.5. The Bardale
  half was right, but part of the Khurana half was missed (a cross-book retrieval gap).

**Other notes:**
- No test question was asked back. They are all clear questions, and the gate never fired.
- CRAG fired 5 times. That includes the 5 no-answer questions, which still ended in "I don't know".

**Not run:** the Phase 10–12b pipeline alone on the test split, so there is no side-by-side on the same 40. Because
the pipeline after the router is the same, the router can cost at most the one blocked question (sim-pk-04).

## Cost

| Item | USD |
|---|---|
| Step 1 smoke (3 questions, gpt-oss L4 cold start) | 0.042 |
| Step 1 tune (67 questions × 4 variants) | 0.127 |
| Router v1 test (242 router calls) | 0.050 |
| Router v2 test | 0.048 |
| Router v3 test | 0.046 |
| Smoke, first attempt (failed on a connection error while the GPU servers booted) | 0.184 |
| Smoke | 0.063 |
| Full TUNE run (incl. the GPUs kept warm from smoke) | 0.196 |
| Vague re-run after the merge fix (both GPUs cold) | 0.220 |
| Vague re-run with the short gate (both GPUs cold) | 0.222 |
| Short-gate check (local only) | 0 |
| Memory test (10 conversations, both GPUs cold) | 0.206 |
| Final test (40 questions, both GPUs cold) | 0.264 |
| **Phase 13 total** | **1.669** (hard stop $2) |

These figures come from the Modal lifecycle logs (`answer.gpu_spent` from the phase start). Every container was
stopped by code at the end of its step. Most of each re-run's cost is cold start, about 2 minutes per GPU.

## Known limits

- The intent set is small (40) and written by me. On the 12 vague messages, one item flipping moves the mean by
  about 0.08.
- The router was revised twice after seeing the 81 and the 40, so its TUNE numbers are partly tuned numbers. The
  test split (run once, after freezing) is the unbiased check.
- The pretend student is a model that knows the real question; real students may pick options less cleanly.
- Run-to-run noise in the answer and judge steps is about ±0.1 on the vague set.
- TUNE questions reuse the books' wording, so they favour the plain search.
- Wall times in the eval are under 32 questions at once with one search lock, so they don't show single-user speed.

## How to run

Qdrant (`qdrant`) and Neo4j (`kg-neo4j`) Docker containers must be up. The keys are read from the git-ignored
`.env`. Every command that boots a GPU checks the $2 hard stop first and stops its containers at the end.

```
uv run agent/graph.py                    # print the graph as Mermaid (no LLM, no GPU)
uv run agent/subquery_test.py smoke      # step 1 on 3 questions (gpt-oss, L4)
uv run agent/subquery_test.py tune       # step 1 on 67 questions
uv run agent/eval_agent.py router_ab     # router with vs without few-shots (gpt-oss)
uv run agent/eval_agent.py smoke         # one message per path through the whole graph (gpt-oss + Qwen)
uv run agent/eval_agent.py tune          # the 40 intent messages end to end + the 81 scored (gpt-oss + Qwen)
uv run agent/eval_agent.py tune_vague    # only the 12 vague messages (the only ones that reach merge)
uv run agent/clarify_gate_check.py       # the gate signals on 81 + 40 (local search only, no GPU)
uv run agent/eval_agent.py memory        # 10 two-turn conversations (7 follow-ups, 3 topic switches)
uv run agent/eval_agent.py test          # THE TEST SPLIT, once, only on his explicit say-so
```

## Outputs

**Code** (committed):
- `agent/graph.py` (+ `graph.mmd`);
- `agent/tools.py`, `agent/prompts.py`, `agent/tracelog.py`;
- `agent/subquery_test.py`, `agent/eval_agent.py`, `agent/clarify_gate_check.py`;
- `langgraph` 1.2.24 added with `uv add`.

**Results** (committed): `results/phase13_agent_tune.json` holds ids and numbers only, no text. Keys:
- `step1_subqueries_*`;
- `router_ab_v2`, `router_ab` (v3);
- `agent_smoke`, `agent_tune`;
- `agent_tune_vague_mergefix`, `agent_tune_vague_gate`;
- `agent_memory`;
- `agent_test` (the test split);
- `clarify_gate_check`.

**Git-ignored:**
- `data/golden/golden_mbbs_intent_tune_v1.jsonl`, `golden_mbbs_memory_tune_v1.jsonl`;
- `data/agent/traces/`: step1, router_ab(_v2), smoke, tune, tune_vague_mergefix, tune_vague_gate, memory and test traces
  (questions, router reasons, clarifying questions, merged questions, answers, chunk ids).
