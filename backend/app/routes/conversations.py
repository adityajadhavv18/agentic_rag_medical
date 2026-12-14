"""Conversations, and the two endpoints that run the agent and stream Server-Sent Events.

Everything that can be refused (not yours, busy, nothing to answer, bad picks) is checked before the stream starts,
so those come back as normal HTTP errors (404 / 409 / 422) instead of an SSE error event.
"""

from fastapi import APIRouter, Depends, HTTPException, Response, status
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from .. import agent_runner as AR
from ..auth import current_user
from ..db import get_db
from ..models import NEW_CHAT_TITLE, Conversation, Message, User, new_id, now
from ..schemas import ClarifyIn, ConversationDetail, ConversationOut, MessageIn, MessageOut, TitleIn

router = APIRouter(prefix="/conversations", tags=["conversations"])

SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
TITLE_CHARS = 60
CLARIFY_FIRST = ("Please answer the clarification questions above first. "
                 "To ask something different, start a new chat.")


def owned(db: Session, conv_id: str, user: User) -> Conversation:
    conv = db.get(Conversation, conv_id)
    if conv is None or conv.user_id != user.id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Conversation not found")
    return conv


def last_message(db: Session, conv_id: str) -> Message | None:
    return db.scalar(select(Message).where(Message.conversation_id == conv_id)
                     .order_by(Message.created_at.desc()).limit(1))


def pending_clarify(db: Session, conv_id: str) -> Message | None:
    """The clarify card this conversation is waiting on, or None.

    His rule (2026-12-14): while a card is pending, the conversation takes no new question; the student answers
    it first, or opens a new chat (the card stays pending there). Only if the agent no longer holds the paused
    question (its checkpoint is gone, e.g. the database was wiped) is the card closed as expired ([]), so the
    conversation cannot get stuck forever."""
    m = last_message(db, conv_id)
    if not (m and m.role == "assistant" and (m.turn or {}).get("kind") == "clarify" and m.clarify_answers is None):
        return None
    if not AR.runner.waiting_on_clarify(conv_id):
        m.clarify_answers = []
        db.commit()
        return None
    return m


def title_from(text: str) -> str:
    t = " ".join(text.split())
    return t if len(t) <= TITLE_CHARS else t[:TITLE_CHARS].rsplit(" ", 1)[0] + "…"


def message_out(m: Message) -> MessageOut:
    return MessageOut(id=m.id, role=m.role, created_at=m.created_at, text=m.text, turn=m.turn,
                      feedback=m.feedback, clarify_answers=m.clarify_answers, web_results=m.web_results)


def claim_or_409(conv_id: str):
    if not AR.runner.claim(conv_id):
        raise HTTPException(status.HTTP_409_CONFLICT, "The assistant is still answering in this conversation")


# ---------- CRUD ----------

@router.get("", response_model=list[ConversationOut])
def list_conversations(user: User = Depends(current_user), db: Session = Depends(get_db)):
    return db.scalars(select(Conversation).where(Conversation.user_id == user.id)
                      .order_by(Conversation.updated_at.desc())).all()


@router.post("", response_model=ConversationOut, status_code=status.HTTP_201_CREATED)
def create_conversation(user: User = Depends(current_user), db: Session = Depends(get_db)):
    conv = Conversation(user_id=user.id, title=NEW_CHAT_TITLE)
    db.add(conv)
    db.commit()
    return conv


@router.get("/{conv_id}", response_model=ConversationDetail)
def get_conversation(conv_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)):
    conv = owned(db, conv_id, user)
    busy = AR.runner.is_busy(conv_id)
    awaiting = not busy and pending_clarify(db, conv_id) is not None
    return ConversationDetail(conversation=ConversationOut.model_validate(conv),
                              messages=[message_out(m) for m in db.scalars(
                                  select(Message).where(Message.conversation_id == conv_id)
                                  .order_by(Message.created_at)).all()],
                              busy=busy, awaiting_clarify=awaiting)


@router.patch("/{conv_id}", response_model=ConversationOut)
def rename_conversation(conv_id: str, body: TitleIn, user: User = Depends(current_user), db: Session = Depends(get_db)):
    conv = owned(db, conv_id, user)
    conv.title = body.title
    db.commit()
    return conv


@router.delete("/{conv_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_conversation(conv_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)):
    conv = owned(db, conv_id, user)
    claim_or_409(conv_id)  # never delete under a running turn
    try:
        db.delete(conv)            # messages go with it (ON DELETE CASCADE)
        db.commit()
        AR.runner.delete_thread(conv_id)  # and the agent's memory of it
    finally:
        AR.runner.release(conv_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


# ---------- the agent (SSE) ----------

@router.post("/{conv_id}/messages")
def send_message(conv_id: str, body: MessageIn, user: User = Depends(current_user), db: Session = Depends(get_db)):
    conv = owned(db, conv_id, user)
    claim_or_409(conv_id)
    try:
        if pending_clarify(db, conv_id) is not None:
            raise HTTPException(status.HTTP_409_CONFLICT, CLARIFY_FIRST)
        user_msg = Message(id=new_id(), conversation_id=conv_id, role="user", text=body.text, created_at=now())
        db.add(user_msg)
        if conv.title == NEW_CHAT_TITLE:
            conv.title = title_from(body.text)
        conv.updated_at = now()
        db.commit()
        job = AR.start_message_turn(conv_id, user_msg.id, body.text, new_id())
    except Exception:
        AR.runner.release(conv_id)
        raise
    return StreamingResponse(job.events(), media_type="text/event-stream", headers=SSE_HEADERS)


@router.post("/{conv_id}/clarify")
def answer_clarify(conv_id: str, body: ClarifyIn, user: User = Depends(current_user), db: Session = Depends(get_db)):
    owned(db, conv_id, user)
    claim_or_409(conv_id)
    try:
        card = pending_clarify(db, conv_id)  # None also when an expired card was just closed
        if card is None:
            raise HTTPException(status.HTTP_409_CONFLICT, "There is no question waiting for your answer")
        ordered = check_picks(card.turn["questions"], body)
        card.clarify_answers = [{"question_id": q["id"], **a} for q, a in zip(card.turn["questions"], ordered)]
        db.commit()
        job = AR.start_clarify_turn(conv_id, card.id, ordered, new_id())
    except Exception:
        AR.runner.release(conv_id)
        raise
    return StreamingResponse(job.events(), media_type="text/event-stream", headers=SSE_HEADERS)


def check_picks(questions: list[dict], body: ClarifyIn) -> list[dict]:
    """Every question answered once, only offered options, "Other" needs its text. Returns the agent's format,
    in question order: [{"selected": [...], "other": str | None}]."""
    by_id = {a.question_id: a for a in body.answers}
    if len(by_id) != len(body.answers) or set(by_id) != {q["id"] for q in questions}:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Answer each question exactly once")
    out = []
    for q in questions:
        a = by_id[q["id"]]
        other = (a.other or "").strip() or None
        if not a.selected:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, f"Pick at least one option for: {q['question']}")
        if any(s not in q["options"] for s in a.selected):
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, f"Unknown option for: {q['question']}")
        if AR.PR.OTHER in a.selected and other is None:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, f"Type your answer for \"Other\": {q['question']}")
        out.append({"selected": list(dict.fromkeys(a.selected)),
                    "other": other if AR.PR.OTHER in a.selected else None})
    return out
