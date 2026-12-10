"""SQLite journal (data/quantdesk.db): every run, every decision (AI and baseline) and every Alpaca order.

Decisions are stored as the full Decision JSON plus key columns for querying. A decision with a GO / GO SMALLER plan
starts with plan_state 'open'; it becomes 'closed' via close_plan() or automatically once every recorded Alpaca order
of the plan is in a terminal status. The schema version lives in PRAGMA user_version.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

from quantdesk.config import ROOT
from quantdesk.types import Decision, OrderPlan

SCHEMA_VERSION = 1
DEFAULT_PATH = ROOT / "data" / "quantdesk.db"
TERMINAL_STATUSES = frozenset({"filled", "canceled", "expired", "rejected", "replaced"})

_SCHEMA_V1 = """
CREATE TABLE IF NOT EXISTS runs (
    run_id   TEXT PRIMARY KEY,
    kind     TEXT NOT NULL DEFAULT 'scan',
    started  TEXT NOT NULL,
    finished TEXT,
    status   TEXT NOT NULL DEFAULT 'running',
    notes    TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS decisions (
    id            INTEGER PRIMARY KEY,
    run_id        TEXT NOT NULL,
    symbol        TEXT NOT NULL,
    as_of         TEXT NOT NULL,
    source        TEXT NOT NULL,
    final         TEXT NOT NULL,
    template      TEXT,
    p_win         REAL,
    plan_state    TEXT,
    closed_reason TEXT,
    json          TEXT NOT NULL,
    recorded      TEXT NOT NULL,
    UNIQUE (run_id, symbol, source)
);
CREATE INDEX IF NOT EXISTS decisions_source_asof ON decisions (source, as_of);
CREATE TABLE IF NOT EXISTS orders (
    alpaca_id        TEXT PRIMARY KEY,
    client_order_id  TEXT,
    parent_id        TEXT,
    run_id           TEXT NOT NULL,
    symbol           TEXT NOT NULL,
    leg              TEXT NOT NULL,
    side             TEXT,
    type             TEXT,
    qty              REAL,
    limit_price      REAL,
    stop_price       REAL,
    status           TEXT,
    filled_avg_price REAL,
    filled_qty       REAL,
    submitted        TEXT,
    updated          TEXT NOT NULL,
    raw              TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS orders_plan ON orders (run_id, symbol);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _f(x) -> Optional[float]:
    try:
        return None if x is None or x == "" else float(x)
    except (TypeError, ValueError):
        return None


def _leg(o: dict, parent_id: Optional[str]) -> str:
    if parent_id is None:
        return "entry" if o.get("side") == "buy" else "exit"
    return "stop_loss" if o.get("type") in ("stop", "stop_limit", "trailing_stop") else "take_profit"


class Journal:
    def __init__(self, path: Path | str | None = None):
        self.path = Path(path) if path is not None else DEFAULT_PATH
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path)
        self.db.row_factory = sqlite3.Row
        self._migrate()

    @classmethod
    def from_settings(cls, settings) -> "Journal":
        return cls(Path(settings.data_dir) / "quantdesk.db")

    def close(self) -> None:
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _migrate(self) -> None:
        v = self.db.execute("PRAGMA user_version").fetchone()[0]
        if v > SCHEMA_VERSION:
            raise RuntimeError(f"{self.path} has schema v{v}; this code knows v{SCHEMA_VERSION}")
        if v < 1:
            with self.db:
                self.db.executescript(_SCHEMA_V1)
                self.db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    @property
    def schema_version(self) -> int:
        return self.db.execute("PRAGMA user_version").fetchone()[0]

    # ------------------------------------------------------------ runs
    def start_run(self, run_id: str, kind: str = "scan", notes: Optional[dict] = None) -> None:
        with self.db:
            self.db.execute("INSERT INTO runs (run_id, kind, started, notes) VALUES (?, ?, ?, ?) "
                            "ON CONFLICT (run_id) DO NOTHING",
                            (run_id, kind, _now(), json.dumps(notes or {}, default=str)))

    def finish_run(self, run_id: str, status: str = "ok", notes: Optional[dict] = None) -> None:
        self.start_run(run_id)
        with self.db:
            row = self.db.execute("SELECT notes FROM runs WHERE run_id = ?", (run_id,)).fetchone()
            merged = {**json.loads(row["notes"]), **(notes or {})}
            self.db.execute("UPDATE runs SET finished = ?, status = ?, notes = ? WHERE run_id = ?",
                            (_now(), status, json.dumps(merged, default=str), run_id))

    def runs(self) -> list[dict]:
        rows = self.db.execute("SELECT * FROM runs ORDER BY started").fetchall()
        return [{**dict(r), "notes": json.loads(r["notes"])} for r in rows]

    # ------------------------------------------------------------ decisions
    def record_decision(self, d: Decision) -> None:
        """Insert or replace by (run_id, symbol, source); a plan already closed stays closed."""
        state = "open" if d.plan is not None and d.final in ("GO", "GO SMALLER") else None
        with self.db:
            self.db.execute(
                "INSERT INTO decisions (run_id, symbol, as_of, source, final, template, p_win, plan_state, json, "
                "recorded) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT (run_id, symbol, source) DO UPDATE SET as_of = excluded.as_of, final = excluded.final, "
                "template = excluded.template, p_win = excluded.p_win, json = excluded.json, "
                "recorded = excluded.recorded, plan_state = CASE WHEN decisions.plan_state = 'closed' "
                "THEN 'closed' ELSE excluded.plan_state END",
                (d.run_id, d.symbol, d.as_of.isoformat(), d.source, d.final, d.template, d.p_win, state,
                 d.model_dump_json(), _now()))

    def decisions(self, source: Optional[str] = None, since: Optional[date] = None) -> list[Decision]:
        """Decisions ordered by as_of, optionally only one source and only as_of >= since."""
        q, args = "SELECT json FROM decisions WHERE 1 = 1", []
        if source:
            q += " AND source = ?"
            args.append(source)
        if since:
            q += " AND as_of >= ?"
            args.append(since.isoformat())
        rows = self.db.execute(q + " ORDER BY as_of, id", args).fetchall()
        return [Decision.model_validate_json(r["json"]) for r in rows]

    def open_plans(self, source: str = "ai") -> list[OrderPlan]:
        rows = self.db.execute("SELECT json FROM decisions WHERE plan_state = 'open' AND source = ? "
                               "ORDER BY as_of, id", (source,)).fetchall()
        return [Decision.model_validate_json(r["json"]).plan for r in rows]

    def close_plan(self, run_id: str, symbol: str, source: str = "ai", reason: str = "") -> bool:
        with self.db:
            cur = self.db.execute("UPDATE decisions SET plan_state = 'closed', closed_reason = ? WHERE run_id = ? "
                                  "AND symbol = ? AND source = ? AND plan_state = 'open'",
                                  (reason, run_id, symbol, source))
        return cur.rowcount > 0

    def plan_state(self, run_id: str, symbol: str, source: str = "ai") -> Optional[str]:
        r = self.db.execute("SELECT plan_state FROM decisions WHERE run_id = ? AND symbol = ? AND source = ?",
                            (run_id, symbol, source)).fetchone()
        return r["plan_state"] if r else None

    # ------------------------------------------------------------ orders
    def _upsert_order(self, o: dict, run_id: str, symbol: str, parent_id: Optional[str]) -> None:
        self.db.execute(
            "INSERT INTO orders (alpaca_id, client_order_id, parent_id, run_id, symbol, leg, side, type, qty, "
            "limit_price, stop_price, status, filled_avg_price, filled_qty, submitted, updated, raw) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT (alpaca_id) DO UPDATE SET status = excluded.status, "
            "filled_avg_price = excluded.filled_avg_price, filled_qty = excluded.filled_qty, "
            "updated = excluded.updated, raw = excluded.raw",
            (o["id"], o.get("client_order_id"), parent_id, run_id, symbol, _leg(o, parent_id), o.get("side"),
             o.get("type"), _f(o.get("qty")), _f(o.get("limit_price")), _f(o.get("stop_price")), o.get("status"),
             _f(o.get("filled_avg_price")), _f(o.get("filled_qty")), o.get("submitted_at"),
             o.get("updated_at") or _now(), json.dumps({k: v for k, v in o.items() if k != "legs"}, default=str)))
        for leg in o.get("legs") or []:
            self._upsert_order(leg, run_id, symbol, o["id"])

    def _auto_close(self, plans: Iterable[tuple[str, str]]) -> None:
        for run_id, symbol in set(plans):
            statuses = [r["status"] for r in self.db.execute(
                "SELECT status FROM orders WHERE run_id = ? AND symbol = ?", (run_id, symbol))]
            if statuses and all(s in TERMINAL_STATUSES for s in statuses):
                self.db.execute("UPDATE decisions SET plan_state = 'closed', closed_reason = 'orders terminal' "
                                "WHERE run_id = ? AND symbol = ? AND source = 'ai' AND plan_state = 'open'",
                                (run_id, symbol))

    def record_orders(self, run_id: str, symbol: str, orders: Iterable[dict]) -> None:
        """Store Alpaca order responses (bracket legs included) for the plan (run_id, symbol)."""
        with self.db:
            for o in orders:
                self._upsert_order(o, run_id, symbol, None)
            self._auto_close([(run_id, symbol)])

    def update_orders(self, orders: Iterable[dict]) -> int:
        """Refresh status / fills of known orders from Alpaca responses (e.g. AlpacaPaper.fills or get_order).
        Unknown top-level orders are ignored. Returns how many top-level orders matched."""
        n, touched = 0, []
        with self.db:
            for o in orders:
                r = self.db.execute("SELECT run_id, symbol, parent_id FROM orders WHERE alpaca_id = ?",
                                    (o.get("id"),)).fetchone()
                if r is None:
                    continue
                self._upsert_order(o, r["run_id"], r["symbol"], r["parent_id"])
                touched.append((r["run_id"], r["symbol"]))
                n += 1
            self._auto_close(touched)
        return n

    def orders_for(self, run_id: str, symbol: str) -> list[dict]:
        rows = self.db.execute("SELECT * FROM orders WHERE run_id = ? AND symbol = ? ORDER BY parent_id IS NOT NULL, "
                               "client_order_id, alpaca_id", (run_id, symbol)).fetchall()
        return [{k: r[k] for k in r.keys() if k != "raw"} for r in rows]
