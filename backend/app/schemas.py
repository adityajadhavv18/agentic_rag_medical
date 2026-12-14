"""Request/response shapes. They mirror the frontend's src/types.ts, so /docs (OpenAPI) is the contract.

Additions to the original spec (all optional for the frontend):
    Message.clarify_answers   what the student picked on a clarify card (None = waiting, [] = expired)
    ConversationDetail.busy   the agent is still working on this conversation
    ConversationDetail.awaiting_clarify   a clarify card is waiting: disable the composer (the API refuses new
                              questions here with 409 until the card is answered; a new chat is always allowed)
    SSE step events carry status "running" | "done" (spinner vs check mark); "done" also has detail and ms
"""

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator

Book = Literal["park_psm", "khurana_ophthal", "dhingra_ent", "bardale_fmt"]


# ---------- assistant turns ----------

class Citation(BaseModel):
    n: int
    book: Book
    book_title: str
    chapter: str
    section: str | None = None
    pages: str          # the book's printed page numbers, formatted: "p. 221" or "pp. 221-223"
    pdf_page: int       # where the passage starts in the PDF (1 = first page of the file): open the viewer here
    pdf_page_end: int   # where it ends (same as pdf_page for a one-page passage)


class BookOut(BaseModel):
    book: Book
    book_title: str
    pages: int          # pages in the PDF
    pdf_url: str        # GET it with the login token; supports Range requests (the viewer loads pages on demand)


class Step(BaseModel):
    node: str
    label: str
    detail: str | None = None
    ms: int | None = None


class ClarifyQuestion(BaseModel):
    id: int
    question: str
    options: list[str]  # the last option is always "Other"


class AnswerTurn(BaseModel):
    kind: Literal["answer"]
    message_id: str
    text: str
    citations: list[Citation]
    steps: list[Step]
    rewritten_question: str | None = None


class IdkTurn(BaseModel):
    kind: Literal["idk"]
    message_id: str
    text: str
    steps: list[Step]


class ClarifyTurn(BaseModel):
    kind: Literal["clarify"]
    message_id: str
    questions: list[ClarifyQuestion]
    steps: list[Step]


class RefusalTurn(BaseModel):
    kind: Literal["refusal"]
    message_id: str
    text: str
    steps: list[Step]


class GreetingTurn(BaseModel):
    kind: Literal["greeting"]
    message_id: str
    text: str
    steps: list[Step]


AssistantTurn = Annotated[AnswerTurn | IdkTurn | ClarifyTurn | RefusalTurn | GreetingTurn, Field(discriminator="kind")]


# ---------- messages and conversations ----------

class ClarifyAnswer(BaseModel):
    question_id: int
    selected: list[str] = Field(default_factory=list, max_length=10)
    other: str | None = Field(default=None, max_length=500)


class WebResult(BaseModel):
    title: str
    url: str
    site: str           # e.g. "who.int"
    snippet: str


class WebSearchOut(BaseModel):
    query: str          # what was searched: the question the agent worked on
    results: list[WebResult]  # top 5 from trusted medical sites; may be empty
    searched_at: datetime


class QuoteOut(BaseModel):   # shown like a traditional quote: the text, the author below it
    quote: str
    author: str


class MessageOut(BaseModel):
    id: str
    role: Literal["user", "assistant"]
    created_at: datetime
    text: str | None = None
    turn: AssistantTurn | None = None
    feedback: Literal["up", "down"] | None = None
    clarify_answers: list[ClarifyAnswer] | None = None
    web_results: WebSearchOut | None = None   # set once the student pressed "Search the web" on this answer


class ConversationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    title: str
    updated_at: datetime


class ConversationDetail(BaseModel):
    conversation: ConversationOut
    messages: list[MessageOut]
    busy: bool = False
    awaiting_clarify: bool = False


# ---------- requests ----------

class AuthIn(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)


class TokenOut(BaseModel):
    token: str


class MeOut(BaseModel):
    email: str


class TitleIn(BaseModel):
    title: str = Field(min_length=1, max_length=200)

    @field_validator("title")
    @classmethod
    def not_blank(cls, v: str) -> str:
        v = " ".join(v.split())
        if not v:
            raise ValueError("title is empty")
        return v


class MessageIn(BaseModel):
    text: str = Field(min_length=1, max_length=4000)

    @field_validator("text")
    @classmethod
    def not_blank(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("message is empty")
        return v


class ClarifyIn(BaseModel):
    answers: list[ClarifyAnswer] = Field(min_length=1, max_length=3)


class FeedbackIn(BaseModel):
    rating: Literal["up", "down"]
    comment: str | None = Field(default=None, max_length=2000)


class WarmupOut(BaseModel):
    status: Literal["warming", "warm"]
