"""Append-only JSONL ledger of every model call, the source of truth for spend and budgets."""
from __future__ import annotations

import json
import threading
from datetime import date, datetime, time
from pathlib import Path
from typing import Any, Iterator

from quantdesk.types import LLMCall


def _local(dt: datetime) -> datetime:
    """Aware local datetime; naive input is taken as local time (datetime.astimezone semantics)."""
    return dt.astimezone()


def start_of_today() -> datetime:
    """Local midnight today (aware)."""
    return datetime.combine(date.today(), time.min).astimezone()


class Ledger:
    """One JSON object per line: `ts` (local, ISO 8601 with offset), `run_id`, `role`, every LLMCall field,
    plus any extras the caller passes (e.g. `attempt`, `kind`)."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self._lock = threading.Lock()

    def record(self, call: LLMCall, run_id: str = "", **extra: Any) -> dict:
        row = {"ts": datetime.now().astimezone().isoformat(timespec="milliseconds"), "run_id": run_id,
               **call.model_dump(), **extra}
        line = json.dumps(row, default=str) + "\n"
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(line)
        return row

    def rows(self, since: datetime | date | None = None, run_id: str | None = None) -> Iterator[dict]:
        """Rows at or after `since` (a date means local midnight; naive datetimes are local),
        optionally only for `run_id`. Unreadable lines are skipped."""
        if not self.path.exists():
            return
        if isinstance(since, date) and not isinstance(since, datetime):
            since = datetime.combine(since, time.min)
        cutoff = _local(since) if since is not None else None
        with self.path.open(encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                    ts = _local(datetime.fromisoformat(row["ts"]))
                except (ValueError, KeyError, TypeError):
                    continue
                if cutoff is not None and ts < cutoff:
                    continue
                if run_id is not None and row.get("run_id") != run_id:
                    continue
                yield row

    def spent_usd(self, since: datetime | date | None = None, run_id: str | None = None) -> float:
        """USD of billed calls (API money, failed calls included) since `since`, optionally for one run."""
        return round(sum(float(r.get("usd") or 0.0) for r in self.rows(since, run_id) if r.get("billed")), 6)
