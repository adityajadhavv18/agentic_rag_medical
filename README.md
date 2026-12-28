# Andromeda: agent architecture

Andromeda is a study assistant for MBBS students. It answers questions from four textbooks, cites the page it used,
and says "I don't know" when the books don't have the answer.

| Book | Subject |
|---|---|
| Park's Preventive and Social Medicine | Public health |
| Khurana Ophthalmology | Eye |
| Dhingra ENT | Ear, nose and throat |
| Bardale Forensic Medicine | Forensic medicine |

The agent is a [LangGraph](https://langchain-ai.github.io/langgraph/) graph with fixed paths. The language model makes
small decisions, such as "is this question clear?", and the code decides what happens next.

## The agent

```mermaid
flowchart TD
    U([Student's message]) --> RW["rewrite<br/>turn a follow-up into a full question"]
    RW --> RT{"router<br/>what kind of message is it?"}

    RT -->|chat| GR["greet<br/>fixed greeting"]
    RT -->|nothing medical| RF["refuse<br/>fixed refusal"]
    RT -->|clear question| RE["retrieve<br/>find the 5 best passages"]
    RT -->|vague| PK["peek<br/>quick look at related topics"]

    PK --> CL["clarify<br/>write 1-3 questions with options"]
    CL --> AU[/"ask_user<br/>pause until the student picks"/]
    AU --> MG["merge<br/>message + picks = one clear question"]
    MG -->|"back to the router, once only"| RT

    RE --> AN["answer<br/>write from the 5 passages, with citations"]
    AN -->|"I don't know"| CR["crag<br/>search again, answer again"]
    AN -->|answered| RM["remember<br/>keep the last 3 turns"]
    CR --> RM
    GR --> RM
    RF --> RM
    RM --> E([Reply to the student])

    classDef llm fill:#0066B1,stroke:#132A33,color:#ffffff
    classDef code fill:#E8F1F6,stroke:#132A33,color:#132A33
    class RW,RT,RE,CL,MG,AN,CR llm
    class GR,RF,PK,AU,RM code
```

Blue steps call the language model. Light steps are plain code or local search.

### What each step does

| Step | What it does |
|---|---|
| `rewrite` | Turns a follow-up like "what about its complications?" into a full question, using the last 3 turns. Skipped on the first message. |
| `router` | Labels the message as chat, not medical, vague or clear. It never judges whether the books cover a topic. A short topic with no question, such as "discharge", is always treated as vague. |
| `greet`, `refuse` | Send a fixed reply. |
| `retrieve` | Finds the 5 most useful passages (see below). |
| `answer` | Writes an answer from those 5 passages only, with citations like [1]. If they don't hold the answer, it says "I don't know". |
| `crag` | Runs only after "I don't know". It writes 1-3 new searches, adds what they find to the first 5 passages, picks the best 5 again and makes one more attempt. |
| `peek` | Runs a quick search so the clarifying questions match what the books contain. |
| `clarify` | Writes 1-3 questions with 2-4 options each. Code adds an "Other" option to every question. |
| `ask_user` | Pauses the graph until the student replies. |
| `merge` | Combines the first message and the picks into one question. |
| `remember` | Saves the turn for follow-ups. |

The agent asks for clarification at most once. If the question is still vague after that, it politely refuses.

## How it finds passages

```mermaid
flowchart LR
    Q([Question]) --> D["Dense search<br/>similar meaning"]
    Q --> B["BM25<br/>exact words"]
    Q --> S["SPLADE<br/>related words"]
    Q --> K["Knowledge graph<br/>linked medical facts"]

    D --> F["Merge the four lists<br/>RRF, top 20"]
    B --> F
    S --> F
    K --> F
    K -->|"up to 3 extra passages"| P["Pool of up to 23"]
    F --> P
    P --> R["Language model<br/>ranks the pool"]
    R --> T([Best 5 passages])
```

- **Qdrant** holds the textbook passages for the first three searches. Each search finds things the others miss.
- **Neo4j** holds medical facts taken from the books. Facts that failed checking are never used.
- **RRF** (reciprocal rank fusion) merges the lists by position, so a passage ranked high in several lists rises.

## The whole system

```mermaid
flowchart LR
    W["Web app<br/>React"] <-->|"live steps and answer text"| API["Backend<br/>FastAPI"]
    API <--> AG["Agent<br/>LangGraph"]
    API <--> PG[("Postgres<br/>users, chats, agent memory")]
    AG --> QD[("Qdrant<br/>passages")]
    AG --> NJ[("Neo4j<br/>medical facts")]
    AG --> LLM["Language model<br/>gpt-4o-mini or gpt-oss-20b"]
```

Each conversation is one LangGraph thread saved in Postgres, so memory and an unanswered clarifying question both
survive a server restart.

## Choosing the language model

Set this in the `.env` file at the root of the repo, then restart the backend:

| `ANSWER_PROVIDER` | Model | Also needed in `.env` |
|---|---|---|
| `openai` | `gpt-4o-mini` (change it with `OPENAI_MODEL`) | `OPENAI_API_KEY` |
| `gptoss` (default) | `gpt-oss-20b`, self-hosted on Modal | `GPTOSS_BASE_URL`, `GPTOSS_MODEL`, `GPTOSS_API_KEY` |

The `QWEN_*` settings are always required, because the shared settings file loads them at startup. Qwen3-32B is used
only to grade answers in evaluations. The agent never calls it.

## Where the code is

| Path | Contents |
|---|---|
| [`agent/graph.py`](agent/graph.py) | The graph: every step and path |
| [`agent/prompts.py`](agent/prompts.py) | Prompts and fixed replies |
| [`agent/tools.py`](agent/tools.py) | Connects the graph to search and answering |
| [`retrieval/`](retrieval) | The four searches, merging and ranking |
| [`answer/`](answer) | Answer writing and the second search |
| [`llm/pilot.py`](llm/pilot.py) | Language model clients and the provider switch |
| [`backend/`](backend) | API, login, saved chats and live streaming |
| [`frontend/`](frontend) | Web app |
| [`deploy/`](deploy) | Docker setup for the server |
