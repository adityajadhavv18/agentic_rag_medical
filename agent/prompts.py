"""Phase 13: prompts, few-shot examples and fixed replies for the LangGraph agent.

Written once (2026-12-05), BEFORE the intent golden set. Router v2 (same day, his request): the router reads the
books' chapter titles, refuses only messages completely outside the books, and sends anything unsure to a
clarifying question; one gout shot added for that rule. The few-shot topics were chosen to share no topic
with any TUNE question or with the intent golden set (data/golden/golden_mbbs_intent_tune_v1.jsonl). The example
"notes" in the clarifier shots are written here by hand: they are not book text.
"""

import json
from functools import cache
from pathlib import Path

BOOKS = {"park_psm": "Park's Preventive and Social Medicine (public health, epidemiology, communicable and "
                     "non-communicable diseases, nutrition, vaccines, health programmes, statistics)",
         "khurana_ophthal": "Khurana Ophthalmology (eye: diseases, optics, surgery)",
         "dhingra_ent": "Dhingra ENT (ear, nose, throat, head and neck)",
         "bardale_fmt": "Bardale Forensic Medicine and Toxicology (injuries, autopsy, identification, death, poisons, "
                        "medical law)"}
BOOK_LIST = "\n".join(f"- {v}" for v in BOOKS.values())
BOOK_SHORT = "Park's PSM, Khurana Ophthalmology, Dhingra ENT and Bardale Forensic Medicine"

GREETING = (f"Hi! I'm your MBBS study assistant. I answer from four textbooks: {BOOK_SHORT}. "
            "What would you like to ask?")
REFUSAL = (f"Sorry, I can only answer questions from {BOOK_SHORT}. This question is outside those books.")
UNCLEAR = (f"Sorry, I still couldn't match your question to {BOOK_SHORT}. Please ask a specific question "
           "from one of those books.")
OTHER = "Other"

# ---------- router ----------

INTENTS = ["in_scope", "vague", "out_of_scope", "chat"]
CHUNKS = Path(__file__).resolve().parent.parent / "data" / "chunks" / "chunks_v1.jsonl"
BOOK_TITLES = {"park_psm": "Park's Preventive and Social Medicine", "khurana_ophthal": "Khurana Ophthalmology",
               "dhingra_ent": "Dhingra ENT", "bardale_fmt": "Bardale Forensic Medicine and Toxicology"}


@cache
def table_of_contents() -> str:
    """The four books' chapter titles (his request 2026-12-05: the router checks real chapters, not a one-line guess).
    Read at run time from the git-ignored chunks file, so no book text is stored in code."""
    chapters = {b: {} for b in BOOK_TITLES}
    for line in CHUNKS.open():
        c = json.loads(line)
        if c["type"] not in ("index", "extra") and c.get("chapter_n") is not None:
            chapters[c["book_id"]].setdefault(c["chapter_n"], c["chapter"])
    return "\n".join(f"{BOOK_TITLES[b]}: " + "; ".join(t for _, t in sorted(ch.items())) for b, ch in chapters.items())


ROUTER_RULES = """You are the front desk of a study assistant that answers ONLY from four MBBS textbooks. Their
chapters:
{toc}

Read the student's message and choose exactly one intent:
- in_scope: a clear medical question whose topic fits one or more of the chapters above. Broad but clear questions
  are in_scope (for example "causes of X"). It is in_scope even if the exact fact may be missing from the books (a
  later step checks the books and can say "I don't know").
- vague: the message cannot be searched as it is, or you are unsure the books cover it. That is: no topic ("what is
  the dose?"); a topic alone with no question asked (one to three words) - ALWAYS vague, even if a chapter covers the
  topic; a word that means different things across the books; a pointer like "it" or "that" with nothing earlier;
  or a medical message where you are not sure any chapter covers it. The assistant will ask the student a clarifying
  question.
- out_of_scope: ONLY when the message is completely outside the books: not medical at all (sport, coding, travel,
  cooking, money, politics ...), or a medical topic that clearly matches none of the chapters. If in any doubt, do
  not choose out_of_scope: choose vague.
- chat: greetings, thanks, goodbyes, small talk, or questions about the assistant itself ("what can you do?").

Check the chapter list before deciding. Return the intent and a one-sentence reason."""


def router_system() -> str:
    return ROUTER_RULES.format(toc=table_of_contents())


ROUTER_SHOTS = [  # (message, intent, reason): topics disjoint from every TUNE and intent-golden question
    ("hello there, good morning", "chat", "A greeting, no question."),
    ("thank you, that helped a lot", "chat", "Thanks, no question."),
    ("who won the football world cup in 2022?", "out_of_scope", "Sport, not medical."),
    ("What are the steps of a laparoscopic appendicectomy?", "out_of_scope",
     "A general-surgery operation; it clearly matches none of the chapters."),
    ("What is the incubation period of chickenpox?", "in_scope",
     "A clear question; Park's has Epidemiology of Communicable Diseases."),
    ("What is the current price of rabies vaccine in India?", "in_scope",
     "A clear question on a covered topic; the books step decides if the price is there."),
    ("causes of epistaxis", "in_scope", "Broad but clear; Dhingra has a chapter on Epistaxis."),
    ("squint", "vague", "A topic alone with no question: types, causes, tests or treatment?"),
    ("what is the dose?", "vague", "No topic: the dose of what?"),
    ("and what about its treatment?", "vague", "'its' points to nothing earlier."),
    ("what diet is best for gout?", "vague", "Medical, but I am not sure any chapter covers it: ask first."),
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
clear, self-contained question that combines the first message with the student's answers. Keep exactly the topics
and aspects the student chose (if they chose several, ask about all of them in the one question). Do not add facts,
topics or aspects they did not choose."""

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
