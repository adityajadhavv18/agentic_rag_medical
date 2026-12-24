"""Passwords (Argon2 via pwdlib) and login tokens (JWT, HS256, sent as `Authorization: Bearer <token>`)."""

from datetime import timedelta

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pwdlib import PasswordHash
from sqlalchemy.orm import Session

from .config import settings
from .db import SessionLocal, get_db
from .models import User, now

_hasher = PasswordHash.recommended()
_DUMMY_HASH = _hasher.hash("not-a-real-password")   # login with an unknown email takes as long as a wrong password
_bearer = HTTPBearer(auto_error=False)
_ALG = "HS256"


def hash_password(password: str) -> str:
    return _hasher.hash(password)


def check_password(password: str, password_hash: str | None) -> bool:
    if password_hash is None:
        _hasher.verify(password, _DUMMY_HASH)
        return False
    return _hasher.verify(password, password_hash)


def make_token(user_id: str) -> str:
    t = now()
    return jwt.encode({"sub": user_id, "iat": t, "exp": t + timedelta(days=settings.jwt_expire_days)},
                      settings.jwt_secret, algorithm=_ALG)


def _unauthorized(detail: str) -> HTTPException:
    return HTTPException(status.HTTP_401_UNAUTHORIZED, detail, headers={"WWW-Authenticate": "Bearer"})


def current_user(creds: HTTPAuthorizationCredentials | None = Depends(_bearer), db: Session = Depends(get_db)) -> User:
    """Dependency for every protected route: a missing, expired or forged token -> 401 (the frontend logs out)."""
    if creds is None:
        raise _unauthorized("Not logged in")
    try:
        payload = jwt.decode(creds.credentials, settings.jwt_secret, algorithms=[_ALG], options={"require": ["exp", "sub"]})
    except jwt.PyJWTError:
        raise _unauthorized("Session expired, please log in again")
    user = db.get(User, payload["sub"])
    if user is None:
        raise _unauthorized("Account not found")
    return user


def current_user_short(creds: HTTPAuthorizationCredentials | None = Depends(_bearer)) -> User:
    """Same check as current_user, but the DB connection is given back at once, before the response is sent.
    For the PDF route: the viewer sends many range requests together, each streaming for a while on a slow phone,
    and holding a pooled connection for each emptied the pool (20) on the server, 2026-12-24."""
    with SessionLocal() as db:
        return current_user(creds, db)
