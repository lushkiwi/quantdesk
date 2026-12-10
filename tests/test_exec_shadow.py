"""Hand-computed shadow-book cases. Plan: entry 100, stop 95 (R = 5), T1 110, T2 120."""
from datetime import date

import pandas as pd
import pytest

from quantdesk.config import Costs
from quantdesk.shadow import simulate_decision, simulate_plan
from quantdesk.types import Decision, OrderPlan

ZERO = Costs(fee_bps=0.0, slippage_bps=0.0)


def plan(qty=2, **kw):
    base = dict(symbol="AAPL", qty=qty, entry=100.0, stop=95.0, target_1=110.0, target_2=120.0,
                risk_usd=qty * 5.0, notional=qty * 100.0, time_stop=date(2026, 11, 13),
                entry_expires=date(2026, 11, 4), run_id="r1")
    base.update(kw)
    return OrderPlan(**base)


def bars(*rows):
    """rows: (iso date, open, high, low, close)."""
    idx = pd.DatetimeIndex([pd.Timestamp(r[0]) for r in rows])
    return pd.DataFrame([r[1:] + (1e6,) for r in rows], index=idx,
                        columns=["open", "high", "low", "close", "volume"]).astype(float)


FILL = ("2026-11-03", 101, 102, 99.5, 100.5)      # intrabar fill at 100


def test_never_filled_open_then_unfilled():
    quiet = [("2026-11-03", 103, 104, 101, 102), ("2026-11-04", 102, 103, 100.5, 101)]
    o = simulate_plan(plan(), bars(*quiet), ZERO)
    assert o.status == "open" and o.entry_date is None and o.r_multiple is None
    o = simulate_plan(plan(), bars(*quiet, ("2026-11-05", 99, 100, 98, 99)), ZERO)
    assert o.status == "unfilled"          # the 11-05 dip is after entry_expires (11-04)
    assert o.entry_date is None and o.r_multiple is None


def test_fill_then_stop():
    o = simulate_plan(plan(), bars(FILL, ("2026-11-04", 99, 99.5, 94, 95)), ZERO)
    assert o.status == "loss" and o.fill_price == 100 and o.entry_date == date(2026, 11, 3)
    assert o.exit_date == date(2026, 11, 4) and o.exit_price == 95
    assert o.r_multiple == pytest.approx(-1.0)


def test_fill_then_t1_then_stop_on_second_half():
    o = simulate_plan(plan(), bars(FILL, ("2026-11-04", 102, 111, 101, 108), ("2026-11-05", 104, 105, 94, 96)), ZERO)
    assert o.status == "win" and o.t1_hit
    assert [g.reason for g in o.legs] == ["target", "stop"]
    assert o.r_multiple == pytest.approx(0.5 * 2.0 + 0.5 * -1.0)        # 0.5
    assert o.exit_date == date(2026, 11, 5) and o.exit_price == pytest.approx(102.5)


def test_fill_then_t1_then_t2():
    o = simulate_plan(plan(), bars(FILL, ("2026-11-04", 102, 111, 101, 108), ("2026-11-05", 115, 121, 114, 119)), ZERO)
    assert o.status == "win"
    assert o.r_multiple == pytest.approx(0.5 * 2.0 + 0.5 * 4.0)         # 3.0
    assert o.gross_r == pytest.approx(3.0)


def test_same_bar_stop_and_t1_is_a_loss():
    o = simulate_plan(plan(), bars(FILL, ("2026-11-04", 100, 111, 94, 105)), ZERO)
    assert o.status == "loss" and not o.t1_hit
    assert o.r_multiple == pytest.approx(-1.0)


def test_gap_through_stop_exits_at_open_and_r_uses_actual_fill():
    # opens below the entry -> fill at the open, 98; next bar opens at 93, below the stop
    o = simulate_plan(plan(), bars(("2026-11-03", 98, 99, 97, 98.5), ("2026-11-04", 93, 94, 92, 93)), ZERO)
    assert o.fill_price == 98 and o.exit_price == 93 and o.status == "loss"
    assert o.r_multiple == pytest.approx((93 - 98) / (98 - 95))        # -1.667


def test_time_stop_at_close():
    days = pd.bdate_range("2026-11-04", "2026-11-13")
    rows = [FILL] + [(d.date().isoformat(), 102, 105, 101, 103) for d in days]
    o = simulate_plan(plan(), bars(*rows), ZERO)
    assert o.status == "time_stop" and o.exit_date == date(2026, 11, 13) and o.exit_price == 103
    assert o.r_multiple == pytest.approx(3 / 5)


def test_t1_then_time_stop_on_second_half_is_a_win():
    days = pd.bdate_range("2026-11-05", "2026-11-13")
    rows = [FILL, ("2026-11-04", 102, 111, 101, 108)] + [(d.date().isoformat(), 106, 108, 104, 107) for d in days]
    o = simulate_plan(plan(), bars(*rows), ZERO)
    assert o.status == "win" and [g.reason for g in o.legs] == ["target", "time_stop"]
    assert o.r_multiple == pytest.approx(0.5 * 2.0 + 0.5 * 7 / 5)


def test_still_open():
    o = simulate_plan(plan(), bars(FILL, ("2026-11-04", 102, 105, 101, 103)), ZERO)
    assert o.status == "open" and o.fill_price == 100 and o.r_multiple is None and not o.resolved


def test_open_after_t1_until_second_half_resolves():
    o = simulate_plan(plan(), bars(FILL, ("2026-11-04", 102, 111, 101, 108)), ZERO)
    assert o.status == "open" and o.t1_hit and o.legs[0].r == pytest.approx(2.0)


def test_costs_per_side():
    o = simulate_plan(plan(), bars(FILL, ("2026-11-04", 99, 99.5, 94, 95)), Costs(fee_bps=1, slippage_bps=5))
    assert o.r_multiple == pytest.approx((95 * 0.9994 - 100 * 1.0006) / 5)   # -1.0234
    assert o.gross_r == pytest.approx(-1.0)


def test_targets_on_fill_bar_only_when_filled_at_open():
    intrabar = simulate_plan(plan(), bars(("2026-11-03", 101, 111, 99, 105)), ZERO)
    assert intrabar.status == "open" and not intrabar.t1_hit           # high may have come before the fill
    at_open = simulate_plan(plan(), bars(("2026-11-03", 99.5, 111, 99, 110)), ZERO)
    assert at_open.t1_hit and at_open.legs[0].exit_price == 110
    assert at_open.legs[0].r == pytest.approx((110 - 99.5) / (99.5 - 95))


def test_stop_on_fill_bar():
    o = simulate_plan(plan(), bars(("2026-11-03", 101, 102, 94, 95)), ZERO)
    assert o.status == "loss" and o.exit_date == date(2026, 11, 3) and o.r_multiple == pytest.approx(-1.0)


def test_one_share_goes_to_t2():
    o = simulate_plan(plan(qty=1), bars(FILL, ("2026-11-04", 102, 111, 101, 108), ("2026-11-05", 104, 105, 94, 96)),
                      ZERO)
    assert len(o.legs) == 1 and o.status == "win" and o.r_multiple == pytest.approx(-1.0)


def test_simulate_decision_ignores_bars_on_or_before_as_of():
    d = Decision(run_id="r1", symbol="AAPL", as_of=date(2026, 11, 2), source="ai", final="GO", plan=plan())
    b = bars(("2026-11-02", 99, 100, 90, 91), FILL, ("2026-11-04", 99, 99.5, 94, 95))
    o = simulate_decision(d, b, ZERO)
    assert o.entry_date == date(2026, 11, 3) and o.r_multiple == pytest.approx(-1.0)
