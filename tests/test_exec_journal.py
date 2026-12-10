import sqlite3
from datetime import date

import pytest

from quantdesk.journal import SCHEMA_VERSION, Journal
from quantdesk.types import Decision, OrderPlan, RuleCheck


@pytest.fixture
def j(tmp_path):
    with Journal(tmp_path / "q.db") as jr:
        yield jr


def plan(symbol="AAPL", run_id="r1", source="ai"):
    return OrderPlan(symbol=symbol, qty=2, entry=100, stop=95, target_1=110, target_2=120, risk_usd=10,
                     notional=200, time_stop=date(2026, 12, 15), entry_expires=date(2026, 12, 2),
                     source=source, run_id=run_id)


def decision(symbol="AAPL", run_id="r1", source="ai", final="GO", as_of=date(2026, 11, 27), with_plan=True):
    return Decision(run_id=run_id, symbol=symbol, as_of=as_of, source=source, final=final,
                    rule_checks=[RuleCheck(name="kill_switch", passed=True)],
                    plan=plan(symbol, run_id, source) if with_plan else None,
                    p_win=0.55 if source == "ai" else None, template="trend_sma")


def alpaca_order(oid, cid, status="new", filled_qty="0", tp_status="held", sl_status="held"):
    return {"id": oid, "client_order_id": cid, "symbol": "AAPL", "side": "buy", "type": "limit", "qty": "1",
            "limit_price": "100", "status": status, "filled_qty": filled_qty, "filled_avg_price": None,
            "updated_at": "2026-11-27T21:00:00Z", "order_class": "bracket",
            "legs": [{"id": oid + "-tp", "client_order_id": "x1", "symbol": "AAPL", "side": "sell", "type": "limit",
                      "qty": "1", "limit_price": "110", "status": tp_status, "filled_qty": "0"},
                     {"id": oid + "-sl", "client_order_id": "x2", "symbol": "AAPL", "side": "sell", "type": "stop",
                      "qty": "1", "stop_price": "95", "status": sl_status, "filled_qty": "0"}]}


def test_schema_version(j, tmp_path):
    assert j.schema_version == SCHEMA_VERSION == 1
    tables = {r[0] for r in j.db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert {"runs", "decisions", "orders"} <= tables
    j.close()
    Journal(tmp_path / "q.db").close()             # reopening is idempotent
    con = sqlite3.connect(tmp_path / "q.db")
    con.execute("PRAGMA user_version = 99")
    con.commit()
    con.close()
    with pytest.raises(RuntimeError):
        Journal(tmp_path / "q.db")


def test_runs(j):
    j.start_run("r1", kind="scan", notes={"universe": 3})
    j.finish_run("r1", status="ok", notes={"candidates": 1})
    (r,) = j.runs()
    assert r["run_id"] == "r1" and r["status"] == "ok" and r["finished"]
    assert r["notes"] == {"universe": 3, "candidates": 1}


def test_decisions_roundtrip_and_filters(j):
    d1 = decision()
    j.record_decision(d1)
    j.record_decision(decision(source="baseline"))
    j.record_decision(decision(symbol="MSFT", run_id="r2", as_of=date(2026, 11, 30), final="NO-GO",
                               with_plan=False))
    assert j.decisions(source="ai")[0] == d1
    assert len(j.decisions()) == 3
    assert [d.symbol for d in j.decisions(since=date(2026, 11, 28))] == ["MSFT"]
    row = j.db.execute("SELECT symbol, as_of, source, final, template, p_win FROM decisions "
                       "WHERE source = 'ai' AND symbol = 'AAPL'").fetchone()
    assert tuple(row) == ("AAPL", "2026-11-27", "ai", "GO", "trend_sma", 0.55)
    j.record_decision(d1)                           # upsert, no duplicate
    assert len(j.decisions(source="ai")) == 2


def test_open_plans_and_close(j):
    j.record_decision(decision())
    j.record_decision(decision(symbol="MSFT", final="NO-GO"))
    j.record_decision(decision(source="baseline"))
    assert [p.symbol for p in j.open_plans("ai")] == ["AAPL"]
    assert [p.source for p in j.open_plans("baseline")] == ["baseline"]
    assert j.close_plan("r1", "AAPL", "ai", reason="test")
    assert j.open_plans("ai") == []
    j.record_decision(decision())                   # re-recording does not reopen it
    assert j.plan_state("r1", "AAPL") == "closed"


def test_orders_record_update_and_auto_close(j):
    j.record_decision(decision())
    j.record_orders("r1", "AAPL", [alpaca_order("o1", "qd-r1-AAPL-1"), alpaca_order("o2", "qd-r1-AAPL-2")])
    rows = j.orders_for("r1", "AAPL")
    assert len(rows) == 6
    assert [r["leg"] for r in rows[:2]] == ["entry", "entry"]
    assert {r["leg"] for r in rows[2:]} == {"take_profit", "stop_loss"}
    assert rows[0]["client_order_id"] == "qd-r1-AAPL-1" and rows[0]["status"] == "new"
    filled = alpaca_order("o1", "qd-r1-AAPL-1", status="filled", filled_qty="1", tp_status="new", sl_status="held")
    filled["filled_avg_price"] = "99.98"
    assert j.update_orders([filled, {"id": "unknown"}]) == 1
    r = next(r for r in j.orders_for("r1", "AAPL") if r["alpaca_id"] == "o1")
    assert r["status"] == "filled" and r["filled_avg_price"] == 99.98 and r["filled_qty"] == 1
    assert j.plan_state("r1", "AAPL") == "open"
    j.update_orders([alpaca_order("o1", "qd-r1-AAPL-1", "filled", "1", "filled", "canceled"),
                     alpaca_order("o2", "qd-r1-AAPL-2", "canceled", "0", "canceled", "canceled")])
    assert j.plan_state("r1", "AAPL") == "closed"
    assert j.open_plans("ai") == []
