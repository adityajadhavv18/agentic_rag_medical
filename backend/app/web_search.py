"""The "Search the web" button (his design, 2026-12-14): kept OUTSIDE the agent, so answers stay textbook-only.

One Tavily search (basic depth = 1 credit) on trusted medical sites only, top 5 links (title, site, snippet).
No LLM, no summary. The caller saves the result on the message, so repeat clicks cost nothing.
Only the question text is sent to Tavily: never the student's email or anything else about them.
"""

from datetime import datetime, timezone
from urllib.parse import urlparse

import httpx

from .config import settings

TAVILY_URL = "https://api.tavily.com/search"
MAX_RESULTS = 5
QUERY_CHARS = 400
SNIPPET_CHARS = 300
TIMEOUT_S = 15

# Trusted medical sources (international + Indian). Tavily searches only these.
TRUSTED_DOMAINS = [
    "who.int", "cdc.gov", "nih.gov", "ncbi.nlm.nih.gov", "medlineplus.gov", "nhs.uk", "nice.org.uk",
    "mohfw.gov.in", "icmr.gov.in", "ncdc.mohfw.gov.in", "nhm.gov.in", "aiims.edu",
    "msdmanuals.com", "medscape.com", "mayoclinic.org", "clevelandclinic.org", "bmj.com", "thelancet.com",
    "aao.org", "entnet.org", "unicef.org",
]


class Unavailable(Exception):
    """Not configured, out of credits, down or slow: the student sees 'unavailable right now'."""


def _site(url: str) -> str:
    host = urlparse(url).netloc.lower()
    return host[4:] if host.startswith("www.") else host


def _snippet(text: str) -> str:
    t = " ".join((text or "").split())
    return t if len(t) <= SNIPPET_CHARS else t[:SNIPPET_CHARS].rsplit(" ", 1)[0] + "…"


def search(query: str) -> dict:
    if not settings.tavily_api_key:
        raise Unavailable("TAVILY_API_KEY is not set")
    q = " ".join(query.split())[:QUERY_CHARS]
    try:
        r = httpx.post(TAVILY_URL, timeout=TIMEOUT_S,
                       headers={"Authorization": f"Bearer {settings.tavily_api_key}"},
                       json={"query": q, "max_results": MAX_RESULTS, "search_depth": "basic",
                             "include_domains": TRUSTED_DOMAINS, "include_answer": False})
        r.raise_for_status()
        raw = r.json().get("results") or []
    except (httpx.HTTPError, ValueError) as e:
        raise Unavailable(str(e)) from e
    results = [{"title": (x.get("title") or _site(x["url"])).strip(), "url": x["url"], "site": _site(x["url"]),
                "snippet": _snippet(x.get("content", ""))}
               for x in raw if isinstance(x, dict) and x.get("url", "").startswith(("http://", "https://"))]
    return {"query": q, "results": results[:MAX_RESULTS], "searched_at": datetime.now(timezone.utc).isoformat()}
