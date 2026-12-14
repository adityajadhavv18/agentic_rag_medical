from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy.orm import Session

from ..auth import current_user
from ..db import get_db
from ..models import Conversation, Message, User, now
from ..schemas import FeedbackIn

router = APIRouter(prefix="/messages", tags=["messages"])


@router.post("/{message_id}/feedback", status_code=status.HTTP_204_NO_CONTENT)
def give_feedback(message_id: str, body: FeedbackIn, user: User = Depends(current_user), db: Session = Depends(get_db)):
    """Thumbs up/down on an assistant message; sending again replaces the earlier rating."""
    m = db.get(Message, message_id)
    conv = db.get(Conversation, m.conversation_id) if m else None
    if m is None or conv is None or conv.user_id != user.id or m.role != "assistant":
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Message not found")
    m.feedback = body.rating
    m.feedback_comment = (body.comment or "").strip() or None
    m.feedback_at = now()
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
