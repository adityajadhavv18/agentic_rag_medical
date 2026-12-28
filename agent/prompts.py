"""Phase 13: prompts, few-shot examples and fixed replies for the LangGraph agent.

Written once (2026-12-05), BEFORE the intent golden set. Router v2 (same day) read the books' chapter titles and
judged coverage from them: it turned away 16 of 81 real questions (v1: 11). Router v3 (2026-12-13, his OK): the
router judges INTENT only, never coverage. Out of scope = nothing medical at all; every medical question goes to
search, and the books step's "I don't know" (after the CRAG round) is the refusal for medical topics the books lack. The few-shot topics were chosen to share no topic
with any TUNE question or with the intent golden set (data/golden/golden_mbbs_intent_tune_v1.jsonl). The example
"notes" in the clarifier shots are written here by hand: they are not book text.
"""

import json

BOOKS = {"park_psm": "Park's Preventive and Social Medicine (public health, epidemiology, communicable and "
                     "non-communicable diseases, nutrition, vaccines, health programmes, statistics)",
         "khurana_ophthal": "Khurana Ophthalmology (eye: diseases, optics, surgery)",
         "dhingra_ent": "Dhingra ENT (ear, nose, throat, head and neck)",
         "bardale_fmt": "Bardale Forensic Medicine and Toxicology (injuries, autopsy, identification, death, poisons, "
                        "medical law)"}
BOOK_LIST = "\n".join(f"- {v}" for v in BOOKS.values())
BOOK_SHORT = "Park's PSM, Khurana Ophthalmology, Dhingra ENT and Bardale Forensic Medicine"

GREETING = (f"Hi! I'm Andromeda, your MBBS study assistant. I answer from four textbooks: {BOOK_SHORT}. "
            "What would you like to ask?")
REFUSAL = (f"Sorry, I can only answer questions from {BOOK_SHORT}. This question is outside those books.")
UNCLEAR = (f"Sorry, I still couldn't match your question to {BOOK_SHORT}. Please ask a specific question "
           "from one of those books.")
OTHER = "Other"

# ---------- router ----------

INTENTS = ["in_scope", "vague", "out_of_scope", "chat"]
ROUTER_RULES = f"""You are the front desk of a study assistant for MBBS students. It answers from four textbooks:
{BOOK_LIST}

Your only job is to see WHAT KIND of message this is. Do NOT judge whether the books contain the answer: a later
step searches the books and says "I don't know" if they do not. Choose exactly one intent:
- in_scope: a clear question on anything medical or health-related, in the widest sense: diseases, the body,
  drugs, poisons, public health, environment and sanitation, occupational health, health programmes and
  organisations, statistics, forensic science, crime scenes, identification, law and ethics as they touch medicine.
  It is in_scope even if you think the books may not have it.
- vague: the message cannot be searched as it is: no topic ("what is the dose?"); a topic alone with no question
  asked (one to three words) - ALWAYS vague; a word that means different things across the books; a pointer like
  "it" or "that" with nothing earlier. The assistant will ask the student a clarifying question.
- out_of_scope: ONLY when the message has nothing to do with medicine or health at all: sport, films, coding,
  travel, cooking recipes, shopping, money, general politics, other school subjects. If it could be studied in any
  MBBS subject, it is NOT out_of_scope.
- chat: greetings, thanks, goodbyes, small talk, or questions about the assistant itself ("what can you do?").

Return the intent and a one-sentence reason."""


def router_system() -> str:
    return ROUTER_RULES


ROUTER_SHOTS = [  # (message, intent, reason): topics disjoint from every TUNE and intent-golden question
    ("hello there, good morning", "chat", "A greeting, no question."),
    ("thank you, that helped a lot", "chat", "Thanks, no question."),
    ("who won the football world cup in 2022?", "out_of_scope", "Sport, nothing medical."),
    ("which laptop should I buy for college?", "out_of_scope", "Shopping, nothing medical."),
    ("What are the steps of a laparoscopic appendicectomy?", "in_scope",
     "A clear medical question; the search step checks the books."),
    ("What is the incubation period of chickenpox?", "in_scope", "A clear medical question."),
    ("What is the current price of rabies vaccine in India?", "in_scope",
     "A clear health question; the search step decides if the price is in the books."),
    ("causes of epistaxis", "in_scope", "Broad but clear: it asks for causes."),
    ("what diet is best for gout?", "in_scope", "A clear medical question; the search step checks the books."),
    # 2026-12-28: gpt-4o-mini refused questions that don't sound medical but are in the books (4 of 81 TUNE)
    ("What is the minimum floor space per person in a house?", "in_scope",
     "Housing standards are part of public health; the search step checks the books."),
    ("When was the Red Cross founded, and by whom?", "in_scope",
     "Health and relief organisations are studied in public health."),
    ("Who can order an inquest into a suspicious death?", "in_scope", "Law as it touches medicine: forensic medicine."),
    ("What should people do during an earthquake?", "in_scope", "Disaster safety is part of public health."),
    ("how do I file my income tax return?", "out_of_scope", "Money and tax, nothing medical."),
    ("squint", "vague", "A topic alone with no question: types, causes, tests or treatment?"),
    ("what is the dose?", "vague", "No topic: the dose of what?"),
    ("and what about its treatment?", "vague", "'its' points to nothing earlier."),
]


def router_messages(message: str, fewshot: bool) -> list[dict]:
    msgs = [{"role": "system", "content": router_system()}]
    if fewshot:
        for m, intent, reason in ROUTER_SHOTS:
            msgs += [{"role": "user", "content": m},
                     {"role": "assistant", "content": json.dumps({"intent": intent, "reason": reason})}]
    return msgs + [{"role": "user", "content": message}]


ROUTER_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["intent", "reason"],
                 "properties": {"intent": {"type": "string", "enum": INTENTS}, "reason": {"type": "string"}}}

# ---------- clarifier ----------

CLARIFY_SYSTEM = f"""A student sent a message too vague to search in four MBBS textbooks:
{BOOK_LIST}

You get the message and short notes on the 15 textbook passages that best match it. Ask the student 1 to 3 short
clarifying questions so their real question becomes clear. Rules:
- Ask the most useful question first (usually: which topic or condition), then which aspect (causes, signs, tests,
  treatment, numbers ...). Ask only what is needed; 1 question is fine.
- Each question has 2 to 4 short options, all different. Build options from topics that appear in the notes, in plain
  words a student would recognise. Do not add an "Other" option: it is added automatically.
- If the notes do not match the message, offer the four subjects (public health, eye, ENT, forensic) as options.
- Never answer the question yourself."""

CLARIFY_SHOTS = [
    {"message": "discharge",
     "notes": ["[Dhingra ENT > Ear > Otitis media] Ear discharge in chronic otitis media: types and what they suggest.",
               "[Khurana > Conjunctiva > Conjunctivitis] Eye discharge: watery, mucoid or purulent, by cause.",
               "[Dhingra ENT > Nose > CSF rhinorrhoea] Clear watery nasal discharge after head injury.",
               "[Park's PSM > Hospital waste] Discharge of hospital effluents and waste rules."],
     "output": {"questions": [
         {"question": "Which discharge do you mean?",
          "options": ["Ear discharge", "Eye discharge", "Watery discharge from the nose (CSF)"]},
         {"question": "What do you want to know about it?", "options": ["Causes", "Types", "Treatment"]}]}},
    {"message": "what is the normal value?",
     "notes": ["[Khurana > Glaucoma > Tonometry] Normal intraocular pressure range and how it is measured.",
               "[Park's PSM > Nutrition > Anaemia] Haemoglobin cut-offs for anaemia by age and sex.",
               "[Dhingra ENT > Hearing tests] Normal hearing threshold in decibels on audiometry."],
     "output": {"questions": [
         {"question": "Normal value of what?",
          "options": ["Eye pressure (IOP)", "Haemoglobin", "Hearing threshold"]}]}},
]

CLARIFY_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["questions"],
                  "properties": {"questions": {"type": "array", "minItems": 1, "maxItems": 3, "items": {
                      "type": "object", "additionalProperties": False, "required": ["question", "options"],
                      "properties": {"question": {"type": "string"},
                                     "options": {"type": "array", "minItems": 2, "maxItems": 4,
                                                 "items": {"type": "string"}}}}}}}


def clarify_user(message: str, notes: list[str]) -> str:
    return f"Message: {message}\n\nNotes on the best-matching passages:\n" + "\n".join(f"- {n}" for n in notes)


def clarify_messages(message: str, notes: list[str]) -> list[dict]:
    msgs = [{"role": "system", "content": CLARIFY_SYSTEM}]
    for s in CLARIFY_SHOTS:
        msgs += [{"role": "user", "content": clarify_user(s["message"], s["notes"])},
                 {"role": "assistant", "content": json.dumps(s["output"])}]
    return msgs + [{"role": "user", "content": clarify_user(message, notes)}]


# ---------- merge (after the student answers) ----------

MERGE_SYSTEM = """A student's first message was too vague, so the assistant asked clarifying questions. Write ONE
clear, self-contained question that combines the first message with the student's answers. Write it AS THE STUDENT
asking the textbook (it goes straight to a textbook search), never as the assistant asking the student: no "would
you like", "are you interested in", "could you tell me which". Keep exactly the topics and aspects the student chose
(if they chose several, ask about all of them in the one question). Do not add facts, topics or aspects they did
not choose."""

MERGE_SHOTS = [  # Phase 13 fix (2026-12-13): merge wrote questions back to the student; topic disjoint from TUNE
    {"message": "discharge",
     "questions": [{"question": "Which discharge do you mean?",
                    "options": ["Ear discharge", "Eye discharge", "Watery discharge from the nose (CSF)", OTHER]},
                   {"question": "What do you want to know about it?", "options": ["Causes", "Types", "Treatment", OTHER]}],
     "answers": [{"selected": ["Ear discharge"], "other": ""}, {"selected": ["Causes", "Types"], "other": ""}],
     "output": {"question": "What are the causes and types of ear discharge?"}},
]

MERGE_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["question"],
                "properties": {"question": {"type": "string"}}}


def merge_user(message: str, questions: list[dict], answers: list[dict]) -> str:
    lines = [f"First message: {message}", "", "Clarifying questions and the student's answers:"]
    for q, a in zip(questions, answers):
        picked = [o for o in a.get("selected", []) if o != OTHER]
        if a.get("other"):
            picked.append(a["other"])
        lines.append(f"- {q['question']} -> {', '.join(picked) if picked else '(no answer)'}")
    return "\n".join(lines)


def merge_messages(message: str, questions: list[dict], answers: list[dict]) -> list[dict]:
    msgs = [{"role": "system", "content": MERGE_SYSTEM}]
    for m in MERGE_SHOTS:
        msgs += [{"role": "user", "content": merge_user(m["message"], m["questions"], m["answers"])},
                 {"role": "assistant", "content": json.dumps(m["output"])}]
    return msgs + [{"role": "user", "content": merge_user(message, questions, answers)}]


# ---------- rewrite (conversation memory, his OK 2026-12-13) ----------

HISTORY_TURNS = 3      # earlier turns the rewrite step sees
REPLY_CHARS = 600      # each earlier reply is cut to this length

REWRITE_SYSTEM = """You help a study assistant for MBBS students follow a conversation. You get the conversation so
far; the LAST user message is the student's new message. Do not answer anything. Decide two things:

- depends_on_history: true ONLY if the new message cannot be understood on its own because it points back to the
  conversation: a pronoun or pointer (it, its, this, that, they, them, these, those, the same, the first one), or a
  missing subject ("and the treatment?", "what about in children?", "dose?"). false if the new message makes sense
  alone: a new topic (even a related one), a complete question, a greeting, thanks or small talk.
- question: if true, rewrite the new message as ONE complete question that names the topic from the conversation,
  asking exactly what the student asks: add no aspects they did not ask. If false, copy the new message exactly.

Examples:
- Earlier: "What is the incubation period of chickenpox?" New: "and how is it spread?" ->
  {"depends_on_history": true, "question": "How is chickenpox spread?"}
- Earlier: "What are the causes of epistaxis?" New: "what about in children?" ->
  {"depends_on_history": true, "question": "What are the causes of epistaxis in children?"}
- Earlier: "What are the causes of epistaxis?" New: "What is the treatment of otitis externa?" ->
  {"depends_on_history": false, "question": "What is the treatment of otitis externa?"}
- Earlier: "What is the incubation period of chickenpox?" New: "thanks, that helped" ->
  {"depends_on_history": false, "question": "thanks, that helped"}"""

REWRITE_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["depends_on_history", "question"],
                  "properties": {"depends_on_history": {"type": "boolean"}, "question": {"type": "string"}}}


def rewrite_messages(history: list[dict], message: str) -> list[dict]:
    """The conversation as real turns (user -> assistant -> ... -> new user message). Each earlier user turn is the
    question the agent actually worked on (after any rewrite or clarification), so its topic is named."""
    msgs = [{"role": "system", "content": REWRITE_SYSTEM}]
    for t in history[-HISTORY_TURNS:]:
        msgs += [{"role": "user", "content": t["question"]},
                 {"role": "assistant", "content": t["reply"][:REPLY_CHARS]}]
    return msgs + [{"role": "user", "content": message}]
