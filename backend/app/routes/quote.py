"""Thought of the day card. The frontend calls POST /daily-quote when the app opens:
    200 + {quote, author}   show the card (and this student is not shown another for 12 hours)
    204                     show nothing (shown less than 12 hours ago, or no quote available)
The 12 hours are counted from when a quote was actually shown, so a quote-service outage does not use up a turn.
Which quote (quote of the day, or a random one if the student already saw it): quotes.pick.

GET /daily-quote gives today's quote without using up a turn: for a browser that has none saved (second device,
private window, cleared data), so its 💡 button still has something to show.
"""

from datetime import timedelta

from fastapi import APIRouter, Depends, Response, status
from sqlalchemy import or_, update
from sqlalchemy.orm import Session

from .. import quotes
from ..auth import current_user
from ..config import settings
from ..db import get_db
from ..models import User, now
from ..schemas import QuoteOut

router = APIRouter(tags=["quote"])


def _no_card() -> Response:
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/daily-quote", response_model=QuoteOut, dependencies=[Depends(current_user)],
            responses={204: {"description": "No quote available"}})
def todays_quote():
    q = quotes.quote_of_the_day.get()
    return QuoteOut(**q) if q else _no_card()


@router.post("/daily-quote", response_model=QuoteOut,
             responses={204: {"description": "No card now (already shown within 12 hours, or no quote available)"}})
def daily_quote(user: User = Depends(current_user), db: Session = Depends(get_db)):
    t = now()
    due_since = t - timedelta(hours=settings.quote_every_hours)
    if user.last_quote_at is not None and user.last_quote_at > due_since:
        return _no_card()                       # not due: no call to the quote service at all
    q = quotes.pick(user.last_quote_text)
    if q is None:
        return _no_card()
    # one atomic update: two tabs opening at the same moment cannot both win the card
    won = db.execute(update(User).where(User.id == user.id, or_(User.last_quote_at.is_(None),
                                                                User.last_quote_at <= due_since))
                     .values(last_quote_at=t, last_quote_text=q["quote"])).rowcount
    db.commit()
    return QuoteOut(**q) if won == 1 else _no_card()
