from datetime import date, datetime, time
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from quantdesk.config import Costs
from quantdesk.journal import Journal
from quantdesk.score import calibration_table, history_state, report
from quantdesk.types import Decision, OrderPlan

ZERO = Costs(fee_bps=0.0, slippage_bps=0.0)


def frame(start, rows):
    """rows of (open, high, low, close) on business days starting at `start`."""
    idx = pd.bdate_range(start, periods=len(rows))
    return pd.DataFrame([r + (1e6,) for r in rows], index=idx,
                        columns=["open", "high", "low", "close", "volume"]).astype(float)


WIN = [(101, 102, 99.5, 100.5), (102, 111, 101, 108), (115, 121, 114, 119)]    # R = 3.0
LOSS = [(101, 102, 99.5, 100.5), (99, 99.5, 94, 95)]                             # R = -1.0
NOFILL = [(103, 104, 101, 102)] * 5                                              # unfilled


def decision(symbol, as_of, source="ai", p=0.6, final="GO", run_id="r1"):
    plan = OrderPlan(symbol=symbol, qty=2, entry=100, stop=95, target_1=110, target_2=120, risk_usd=10,
                     notional=200, time_stop=as_of + pd.Timedelta(days=30).to_pytimedelta(),
                     entry_expires=as_of + pd.Timedelta(days=2).to_pytimedelta(), source=source, run_id=run_id)
    return Decision(run_id=run_id, symbol=symbol, as_of=as_of, source=source, final=final, plan=plan,
                    p_win=p if source == "ai" else None)


@pytest.fixture
def j(tmp_path):
    with Journal(tmp_path / "q.db") as jr:
        yield jr


def test_report(j):
    d0 = date(2026, 11, 2)
    j.record_decision(decision("WINR", d0, p=0.6))
    j.record_decision(decision("LOSR", d0, p=0.7))
    j.record_decision(decision("NOFL", d0, source="baseline"))
    j.record_decision(Decision(run_id="r1", symbol="SKIP", as_of=d0, source="ai", final="NO-GO"))
    series = {"WINR": WIN, "LOSR": LOSS, "NOFL": NOFILL}
    asked = []

    def bars_fn(symbol, start):
        asked.append((symbol, start))
        if symbol == "SPY":
            return frame("2026-11-02", [(100, 100, 100, 100), (105, 105, 105, 105), (110, 110, 110, 110)])
        return frame("2026-11-03", series[symbol])

    md = report(j, bars_fn, ZERO)
    assert "| ai | 2 | 2 | 2 | 50% | +1.00 | +2.00 |" in md
    assert "| baseline | 1 | 0 | 0 | - | - | - |" in md
    assert "Brier score 0.325" in md                       # ((0.6-1)^2 + (0.7-0)^2) / 2
    assert "| 0.6 - 0.8 | 2 | 0.65 | 50% |" in md
    assert "SPY from the close of 2026-11-02 to the close of 2026-11-04: +10.00%" in md
    assert ("SKIP", d0) not in asked and ("WINR", d0) in asked


def test_report_empty(j):
    assert "No GO" in report(j, lambda s, d: None)


def test_calibration_buckets_include_one():
    t = calibration_table([(1.0, 1.0), (0.0, 0.0), (0.2, 1.0)])
    assert "| 0.8 - 1.0 | 1 | 1.00 | 100% |" in t and "| 0.0 - 0.2 | 1 | 0.00 | 0% |" in t
    assert "| 0.2 - 0.4 | 1 | 0.20 | 100% |" in t


def _history_fixture(j, n_win, n_loss_last):
    """n_win wins first, then n_loss_last losses as the newest calls; one symbol per call."""
    kinds = {}
    start = date(2026, 1, 5)
    for i in range(n_win + n_loss_last):
        as_of = (pd.Timestamp(start) + pd.offsets.BDay(5 * i)).date()
        sym = f"S{i:02d}"
        kinds[sym] = (as_of, WIN if i < n_win else LOSS)
        j.record_decision(decision(sym, as_of, p=0.6, run_id=f"r{i}"))

    def bars_fn(symbol, start):
        as_of, rows = kinds[symbol]
        return frame((pd.Timestamp(as_of) + pd.offsets.BDay(1)).date(), rows)
    return kinds, bars_fn


def test_history_state_streak_and_calibration(j):
    kinds, bars_fn = _history_fixture(j, n_win=8, n_loss_last=14)        # 22 resolved, hit rate 8/22
    h = history_state(j, bars_fn, ZERO)
    assert h.resolved_calls == 22 and h.consecutive_losses == 14
    assert h.calibration_scale == pytest.approx((8 / 22) / 0.6)
    last_as_of = kinds["S21"][0]
    exit_day = (pd.Timestamp(last_as_of) + pd.offsets.BDay(2)).date()
    assert h.last_loss_time == datetime.combine(exit_day, time(16), tzinfo=ZoneInfo("America/New_York"))


def test_history_state_needs_20_calls(j):
    _, bars_fn = _history_fixture(j, n_win=2, n_loss_last=3)
    h = history_state(j, bars_fn, ZERO)
    assert h.resolved_calls == 5 and h.consecutive_losses == 3 and h.calibration_scale == 1.0


def test_history_state_baseline_ignored_and_scale_capped(j):
    _, bars_fn = _history_fixture(j, n_win=20, n_loss_last=0)
    h = history_state(j, bars_fn, ZERO)
    assert h.consecutive_losses == 0 and h.last_loss_time is None and h.calibration_scale == 1.0
