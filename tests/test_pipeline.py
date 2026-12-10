"""Offline wiring test for pipeline.scan: fake data, fake models, fake broker, real rules and journal."""
from __future__ import annotations

import dataclasses
from datetime import date

import numpy as np
import pandas as pd
import pytest

from quantdesk import config, pipeline
from quantdesk.journal import Journal
from quantdesk.llm.base import LLMError
from quantdesk.llm.ledger import Ledger
from quantdesk.types import (AccountState, BacktestResult, Critique, LLMCall, Metrics, ScreenResult, Thesis,
                             Verdict)

TODAY = date(2026, 11, 27)


def _bars(n=600, seed=1):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0008, 0.012, n)))
    idx = pd.bdate_range(end=pd.Timestamp(TODAY), periods=n)
    return pd.DataFrame({"open": close * 0.999, "high": close * 1.01, "low": close * 0.99, "close": close,
                         "volume": np.full(n, 5e7)}, index=idx)


class FakeData:
    def daily_bars(self, symbol, start, end=None):
        return _bars(seed=sum(map(ord, symbol)))

    def news(self, symbol, days=14, limit=20):
        return []


class FakeEdgar:
    enabled = False
    warnings: list = []

    def recent_filings(self, symbol, days=30):
        return []


class FakeBroker:
    def __init__(self):
        self.sent = []

    def account_state(self):
        open_syms = sorted({p.symbol for p in self.sent})
        return AccountState(equity=10_000, last_equity=10_000, open_order_symbols=open_syms,
                            open_order_notional={p.symbol: p.notional for p in self.sent})

    def is_tradable(self, symbol):
        return True

    def submit(self, plan):
        self.sent.append(plan)
        return [{"id": f"o-{plan.symbol}-{i}", "client_order_id": f"qd-{plan.run_id}-{plan.symbol}-{i}",
                 "symbol": plan.symbol, "side": "buy", "type": "limit", "qty": str(plan.qty), "status": "new",
                 "legs": []} for i in (1, 2)]

    def get_order(self, order_id):
        return None


def _screen(symbol, bars, ctx, settings, templates=None):
    res = BacktestResult(symbol=symbol, template="trend_sma", oos=Metrics(sharpe=0.9, trades=30),
                         buy_hold_oos=Metrics(sharpe=0.5), folds=8, embargo_bars=200, n_trials=27,
                         deflated_sharpe=0.9, current_params={"fast": 50, "slow": 200}, current_position=1,
                         bars_since_entry=1)
    return ScreenResult(symbol=symbol, as_of=bars.index[-1].date(), results=[res], candidate=symbol != "FLAT",
                        best="trend_sma" if symbol != "FLAT" else None, reasons=["trend_sma: PASS"])


def _fake_llm(replies):
    class FakeLLM:
        def __init__(self, settings, ledger, run_id, dry_run=False):
            self.dry_run = dry_run

        def ask(self, role, system, prompt, schema_cls):
            call = LLMCall(role=role, backend="fake", model="fake", billed=False)
            if self.dry_run:
                return None, call
            r = replies[role]
            if isinstance(r, Exception):
                raise r
            return r, call
    return FakeLLM


THESIS = Thesis(direction="long", horizon_days=20, thesis="t", edge="e", other_side="o",
                supporting_template="trend_sma", invalidation="i")
CRITIC_OK = Critique(strongest_bear_case="b", suggestion="GO", confidence=0.5)
VERDICT_GO = Verdict(verdict="GO", p_win=0.6, stop_atr=2.0, target_1_r=1.5, target_2_r=3.0, horizon_days=20,
                     reasons=["r"], agree_with_critic=True)


@pytest.fixture
def desk(tmp_path, monkeypatch):
    s = config.load()
    s = dataclasses.replace(s, universe=("AAA", "BBB", "FLAT"), data_dir=tmp_path, reports_dir=tmp_path / "reports",
                            limits=dataclasses.replace(s.limits, kill_switch="KILL-test-never-exists"))
    (tmp_path / "reports").mkdir()
    monkeypatch.setattr(pipeline, "screen_symbol", _screen)
    monkeypatch.setattr(pipeline, "earnings", lambda sym: (None, []))
    return pipeline.Desk(settings=s, data=FakeData(), edgar=FakeEdgar(), journal=Journal(tmp_path / "j.db"),
                         ledger=Ledger(tmp_path / "ledger.jsonl"), broker=FakeBroker())


def test_go_is_journaled_and_sent_baseline_is_not(desk, monkeypatch):
    monkeypatch.setattr(pipeline, "LLM", _fake_llm({"thesis": THESIS, "critic": CRITIC_OK, "judge": VERDICT_GO}))
    r = pipeline.scan(desk, today=TODAY)
    assert [a.symbol for a in r.analyses] == ["AAA", "BBB"]           # FLAT is not a candidate
    assert all(a.ai.final in ("GO", "GO SMALLER") and a.ai.plan for a in r.analyses)
    assert {p.symbol for p in desk.broker.sent} == {"AAA", "BBB"}
    assert all(p.source == "ai" for p in desk.broker.sent)
    sources = sorted(d.source for d in desk.journal.decisions())
    assert sources == ["ai", "ai", "baseline", "baseline"]
    assert desk.journal.orders_for(r.run_id, "AAA")
    assert r.report_path and "## AAA" in open(r.report_path).read()


def test_ai_failure_fails_closed(desk, monkeypatch):
    err = LLMError("boom", LLMCall(role="judge", backend="fake", model="fake", ok=False), "limit")
    monkeypatch.setattr(pipeline, "LLM", _fake_llm({"thesis": THESIS, "critic": CRITIC_OK, "judge": err}))
    r = pipeline.scan(desk, today=TODAY)
    assert all(a.ai.final == "NO-GO" and a.ai.plan is None for a in r.analyses)
    assert any("AI unavailable (limit)" in n for a in r.analyses for n in a.ai.notes)
    assert desk.broker.sent == []
    assert all(a.baseline.final != "NO-GO" for a in r.analyses)        # the baseline still gets its shadow decision


def test_confident_critic_caps_judge_at_half_size(desk, monkeypatch):
    veto = Critique(strongest_bear_case="b", suggestion="NO-GO", confidence=0.9)
    monkeypatch.setattr(pipeline, "LLM", _fake_llm({"thesis": THESIS, "critic": veto, "judge": VERDICT_GO}))
    r = pipeline.scan(desk, today=TODAY, send_orders=False)
    assert all(a.ai.final == "GO SMALLER" for a in r.analyses)
    assert desk.broker.sent == []                                        # --no-send


def test_neutral_thesis_skips_critic_and_judge(desk, monkeypatch):
    neutral = THESIS.model_copy(update={"direction": "neutral"})
    replies = {"thesis": neutral, "critic": AssertionError("critic called"), "judge": AssertionError("judge called")}
    monkeypatch.setattr(pipeline, "LLM", _fake_llm(replies))
    r = pipeline.scan(desk, today=TODAY)
    assert all(a.ai.final == "NO-GO" for a in r.analyses) and desk.broker.sent == []


def test_dry_run_writes_no_journal_and_sends_nothing(desk, monkeypatch):
    monkeypatch.setattr(pipeline, "LLM", _fake_llm({"thesis": THESIS, "critic": CRITIC_OK, "judge": VERDICT_GO}))
    r = pipeline.scan(desk, today=TODAY, dry_run=True)
    assert r.dry_run and not r.sent and desk.broker.sent == []
    assert desk.journal.decisions() == [] and desk.journal.runs() == []


def test_kill_switch_blocks_everything(desk, monkeypatch, tmp_path):
    monkeypatch.setattr(pipeline, "LLM", _fake_llm({"thesis": THESIS, "critic": CRITIC_OK, "judge": VERDICT_GO}))
    monkeypatch.setattr(config, "ROOT", tmp_path)
    (tmp_path / desk.settings.limits.kill_switch).write_text("on")
    r = pipeline.scan(desk, today=TODAY)
    assert all(a.ai.final == "NO-GO" and a.baseline.final == "NO-GO" for a in r.analyses)
    assert desk.broker.sent == []
