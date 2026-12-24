"""MBBS Study Assistant API (FastAPI).

    cd backend && docker compose up -d                                  # Postgres
    uv run uvicorn backend.app.main:app --port 8000                    # from the repo root
    open http://127.0.0.1:8000/docs                                    # every route, try them by hand

Needs Qdrant and Neo4j running (the agent's search) and the repo-root .env (gpt-oss on Modal).
"""

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .agent_runner import runner
from .config import settings
from .db import Base, engine
from .routes import auth, books, conversations, messages, quote, system

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(engine)   # our tables (no migrations yet: tables are only added, never altered)
    runner.start()                     # LangGraph checkpoint tables + the agent graph
    yield
    runner.stop()


app = FastAPI(title="MBBS Study Assistant API", version="0.1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_list, allow_credentials=False,
                   allow_methods=["*"], allow_headers=["Authorization", "Content-Type", "Range"],
                   expose_headers=["Accept-Ranges", "Content-Range", "Content-Length"])  # PDF.js range loading

for r in (auth.router, conversations.router, messages.router, books.router, quote.router, system.router):
    app.include_router(r)
