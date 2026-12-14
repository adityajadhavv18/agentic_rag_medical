import threading

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from .. import web_search as WS
from ..auth import current_user
from ..db import get_db
from ..models import Conversation, Message, User, now
from ..schemas import FeedbackIn, WebSearchOut

router = APIRouter(prefix="/messages", tags=["messages"])

WEB_SEARCH_KINDS = ("answer", "idk")   # not under greetings, refusals or clarify cards
UNAVAILABLE = "Web search is unavailable right now. Please try again later."

_searching: set[str] = set()           # a double click must not spend two Tavily credits
_searching_lock = threading.Lock()


def owned_assistant_message(db: Session, message_id: str, user: User) -> Message:
    m = db.get(Message, message_id)
    conv = db.get(Conversation, m.conversation_id) if m else None
    if m is None or conv is None or conv.user_id != user.id or m.role != "assistant":
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Message not found")
    return m


@router.post("/{message_id}/feedback", status_code=status.HTTP_204_NO_CONTENT)
def give_feedback(message_id: str, body: FeedbackIn, user: User = Depends(current_user), db: Session = Depends(get_db)):
    """Thumbs up/down on an assistant message; sending again replaces the earlier rating."""
    m = owned_assistant_message(db, message_id, user)
    m.feedback = body.rating
    m.feedback_comment = (body.comment or "").strip() or None
    m.feedback_at = now()
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/{message_id}/web-search", response_model=WebSearchOut)
def web_search(message_id: str, user: User = Depends(current_user), db: Session = Depends(get_db)):
    """The "Search the web" button under an answer: top 5 links from trusted medical sites (web_search.py).
    Searched once per message; later clicks and reloads return the saved results."""
    m = owned_assistant_message(db, message_id, user)
    if (m.turn or {}).get("kind") not in WEB_SEARCH_KINDS:
        raise HTTPException(status.HTTP_409_CONFLICT, "Web search is offered only under answers")
    if m.web_results:
        return m.web_results
    with _searching_lock:
        if message_id in _searching:
            raise HTTPException(status.HTTP_409_CONFLICT, "Already searching")
        _searching.add(message_id)
    try:
        query = m.question or db.scalar(  # older messages: the student's message before this answer
            select(Message.text).where(Message.conversation_id == m.conversation_id, Message.role == "user",
                                       Message.created_at < m.created_at)
            .order_by(Message.created_at.desc()).limit(1))
        if not query:
            raise HTTPException(status.HTTP_409_CONFLICT, "Nothing to search for")
        try:
            res = WS.search(query)
        except WS.Unavailable:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, UNAVAILABLE)
        m.web_results = res
        db.commit()
        return res
    finally:
        with _searching_lock:
            _searching.discard(message_id)
