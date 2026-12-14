from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import text

from .. import agent_runner as AR
from ..auth import current_user
from ..db import SessionLocal
from ..schemas import WarmupOut

router = APIRouter(tags=["system"])


@router.get("/health")
def health():
    """No LLM, no GPU: is the API up and can it reach Postgres?"""
    try:
        with SessionLocal() as db:
            db.execute(text("SELECT 1"))
    except Exception:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "database unreachable")
    return {"status": "ok"}


@router.post("/warmup", response_model=WarmupOut, dependencies=[Depends(current_user)])
def warmup():
    """Wakes the gpt-oss GPU on Modal in the background (logged-in users only: every cold start costs money)."""
    return WarmupOut(status=AR.runner.warmup())
