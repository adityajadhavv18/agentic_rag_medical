"""Database tables. LangGraph keeps its own checkpoint tables in the same database (created by PostgresSaver.setup());
a conversation's id is also its LangGraph thread_id.

    users          one row per student
    conversations  one chat; deleting it deletes its messages (ON DELETE CASCADE) and its checkpoints (agent_runner)
    messages       user messages (text) and assistant turns (turn = the AssistantTurn JSON the browser renders)
"""

import uuid
from datetime import datetime, timezone

from sqlalchemy import DateTime, ForeignKey, Index, String, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from .db import Base

NEW_CHAT_TITLE = "New chat"


def new_id() -> str:
    return str(uuid.uuid4())


def now() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    email: Mapped[str] = mapped_column(String(320), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(255))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    # thought of the day: when this student was last shown a quote (shown at most once per 12 hours)
    last_quote_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # the text of that quote: the next card is a random quote if today's quote of the day is this one
    last_quote_text: Mapped[str | None] = mapped_column(Text)


class Conversation(Base):
    __tablename__ = "conversations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    title: Mapped[str] = mapped_column(String(200), default=NEW_CHAT_TITLE)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now, index=True)


class Message(Base):
    __tablename__ = "messages"
    __table_args__ = (Index("ix_messages_conversation_created", "conversation_id", "created_at"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    conversation_id: Mapped[str] = mapped_column(ForeignKey("conversations.id", ondelete="CASCADE"))
    role: Mapped[str] = mapped_column(String(16))                  # "user" | "assistant"
    text: Mapped[str | None] = mapped_column(Text)                 # user messages
    turn: Mapped[dict | None] = mapped_column(JSONB)               # assistant messages: AssistantTurn
    # clarify turns only: None = still waiting (the conversation takes no new question until answered),
    # [] = expired (the agent lost the paused question, e.g. checkpoints wiped), otherwise the student's picks
    # [{question_id, selected, other}]
    clarify_answers: Mapped[list | None] = mapped_column(JSONB)
    # assistant messages: the agent's full internal step log (graph.py `steps`); kept for debugging and for
    # reading feedback, never sent to the browser
    agent_steps: Mapped[list | None] = mapped_column(JSONB)
    # assistant messages: the question the agent worked on (rewritten from the chat / merged after a clarify card);
    # the web search button searches this, not a bare follow-up like "and its treatment?"
    question: Mapped[str | None] = mapped_column(Text)
    # web search button: {"query", "results": [{title, url, site, snippet}], "searched_at"}; saved so a second
    # click or a reload costs no Tavily credits
    web_results: Mapped[dict | None] = mapped_column(JSONB)
    feedback: Mapped[str | None] = mapped_column(String(8))        # "up" | "down"
    feedback_comment: Mapped[str | None] = mapped_column(Text)
    feedback_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
