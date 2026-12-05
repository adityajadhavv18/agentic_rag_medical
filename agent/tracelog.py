"""Phase 13: one event log for every step the agent takes (his request, 2026-12-05).

Every node writes one JSON line per action or decision: which node, what it did, what it decided and why, with
timings and token counts. The same logger is used by the step tests and, later, by the LangGraph agent, so a
question's full path (router -> refine -> searches -> pool -> rerank -> answer -> CRAG ...) can be read back in order.

    t = Trace(ROOT / "data" / "agent" / "traces" / "run.jsonl", run_id="...")
    t.log("xb-03", "refine", "subqueries", variant="orig+upto3", searches=[...], tokens_in=..., s=...)

Traces hold questions, queries and chunk ids (no book text), and live in git-ignored data/agent/traces/.
"""

import json
import threading
from datetime import datetime, timezone
from pathlib import Path


class Trace:
    def __init__(self, path: Path, run_id: str):
        self.path, self.run_id = Path(path), run_id
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._seq = 0

    def log(self, qid: str, node: str, action: str, **details) -> dict:
        """Append one event; safe to call from many threads (concurrent LLM calls)."""
        with self._lock:
            self._seq += 1
            ev = {"seq": self._seq, "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                  "run_id": self.run_id, "qid": qid, "node": node, "action": action, **details}
            with self.path.open("a") as f:
                f.write(json.dumps(ev, ensure_ascii=False) + "\n")
        return ev

    def events(self, qid: str | None = None) -> list[dict]:
        if not self.path.exists():
            return []
        evs = [json.loads(line) for line in self.path.read_text().splitlines() if line.strip()]
        return [e for e in evs if e["run_id"] == self.run_id and (qid is None or e["qid"] == qid)]
