"""Thought of the day (his design, 2026-12-14), from API Ninjas (free tier, 3,000 credits/month).

A card is due every 12 hours per student (routes/quote.py). Which quote it shows:
    1. today's quote of the day (/v2/quoteoftheday), unless this student already saw it;
    2. otherwise a random quote (/v2/randomquotes, categories success + wisdom, no religion/politics),
       e.g. the second card of the day for a student who studies morning and night.
The choice compares quote TEXT with the last quote this student saw (not clock times), so time zones, late nights
and API Ninjas changing its quote of the day at odd hours never show a student the same quote twice in a row.
If the quote of the day is unavailable, the random quote is used; if neither is available, no card.

Both quotes are fetched at most once an hour and shared by ALL students (in memory): at most ~1,440 calls a month
however many students there are. Only quote + author are passed on (work and categories are dropped). A missing
key, an error, a slow reply (>3 s) or an odd reply = no quote from that source; after a failure a source waits
5 minutes before trying again, so a dead service is not hammered.
"""

import logging
import threading
import time

import httpx

from .config import settings

log = logging.getLogger("mbbs.quotes")

API = "https://api.api-ninjas.com/v2"
REFRESH_S = 3600
RETRY_AFTER_FAIL_S = 300
TIMEOUT_S = 3
MAX_CHARS = 400
RANDOM_PARAMS = {"categories": "success,wisdom", "exclude_categories": "religion,politics"}


class _Source:
    """One API Ninjas endpoint, cached for an hour, shared by all students."""

    def __init__(self, path: str, params: dict | None = None):
        self.url, self.params = f"{API}/{path}", params
        self._lock = threading.Lock()
        self._quote: dict | None = None
        self._fetched = 0.0
        self._failed = 0.0

    def _fetch(self) -> dict | None:
        if not settings.api_ninjas_api_key:
            return None
        try:
            r = httpx.get(self.url, params=self.params, timeout=TIMEOUT_S,
                          headers={"X-Api-Key": settings.api_ninjas_api_key})
            r.raise_for_status()
            data = r.json()
            item = data[0] if isinstance(data, list) else data   # a one-item list, or a plain object
            q, a = " ".join(str(item.get("quote", "")).split()), " ".join(str(item.get("author", "")).split())
        except Exception as e:
            log.info("quote unavailable (%s): %s", self.url, e)
            return None
        if not q or len(q) > MAX_CHARS or not a:
            log.info("no usable quote in the reply (%s)", self.url)
            return None
        return {"quote": q, "author": a}

    def get(self) -> dict | None:
        with self._lock:
            t = time.monotonic()
            if self._quote is not None and t - self._fetched < REFRESH_S:
                return self._quote
            if self._failed and t - self._failed < RETRY_AFTER_FAIL_S:
                return None
            q = self._fetch()
            if q is None:
                self._failed = t
                return None
            self._quote, self._fetched, self._failed = q, t, 0.0
            return q


quote_of_the_day = _Source("quoteoftheday")
random_quote = _Source("randomquotes", RANDOM_PARAMS)


def pick(last_seen: str | None) -> dict | None:
    """The quote for a student whose card is due, or None (no card). last_seen = the last quote text they saw."""
    qotd = quote_of_the_day.get()
    if qotd is not None and qotd["quote"] != last_seen:
        return qotd
    rnd = random_quote.get()
    if rnd is not None and rnd["quote"] != last_seen:
        return rnd
    return None
