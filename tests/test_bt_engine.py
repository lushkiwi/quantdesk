"""Engine accounting on hand-computed examples."""
from __future__ import annotations

import math
import statistics
from datetime import date

import numpy as np
import pandas as pd
import pytest

from quantdesk.backtest.engine import PROFIT_FACTOR_CAP, Trade, max_drawdown, metrics, simulate
from quantdesk.config import Costs

COSTS = Costs(fee_bps=6.0, slippage_bps=4.0)       # 10 bps per side = 0.001


def bars_from_close(close) -> pd.DataFrame:
    c = np.asarray(close, dtype=float)
    idx = pd.bdate_range("2024-01-01", periods=c.size)   # Mon 2024-01-01 ...
    return pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "volume": 1.0}, index=idx)


# closes give returns [0, +10%, +10%, -10%, 0, +10%, +10%, 0]
CLOSE = [100, 110, 121, 108.9, 108.9, 119.79, 131.769, 131.769]
POS = [1, 1, 0, 1, 0, 1, 1, 1]
# held from prior close: [0, 1, 1, 0, 1, 0, 1, 1]; |change|: [1, 0, 1, 1, 1, 1, 0, 0]
EXPECTED = [-0.001, 0.10, 0.099, -0.001, -0.001, -0.001, 0.10, 0.0]


def test_returns_costs_and_timing():
    bars = bars_from_close(CLOSE)
    ret, trades = simulate(bars, pd.Series(POS, index=bars.index), COSTS)
    assert ret.index.equals(bars.index)
    np.testing.assert_allclose(ret.to_numpy(), EXPECTED, atol=1e-12)


def test_position_decided_at_close_earns_next_day():
    bars = bars_from_close([100, 100, 120, 60])
    ret, _ = simulate(bars, [0, 1, 0, 0], Costs(0, 0))
    # long decided at close of bar 1 earns bar 2's +20% only; bar 3's -50% is not earned
    np.testing.assert_allclose(ret.to_numpy(), [0, 0, 0.2, 0])


def test_trade_list():
    bars = bars_from_close(CLOSE)
    _, trades = simulate(bars, POS, COSTS)
    d = bars.index
    assert len(trades) == 2                                  # the position opened on bar 5 is still open
    a, b = trades
    assert (a.entry_date, a.exit_date, a.bars_held) == (d[0].date(), d[2].date(), 2)
    assert a.ret == pytest.approx(0.999 * 1.10 * 1.099 - 1)  # entry cost, +10%, +10% less exit cost
    assert (b.entry_date, b.exit_date, b.bars_held) == (d[3].date(), d[4].date(), 1)
    assert b.ret == pytest.approx(0.999 * 0.999 - 1)          # flat day, costs both sides
    assert isinstance(a.entry_date, date)


def test_metrics_hand_computed():
    bars = bars_from_close(CLOSE)
    pos = pd.Series(POS, index=bars.index)
    ret, trades = simulate(bars, pos, COSTS)
    m = metrics(ret, trades, pos)
    growth = math.prod(1 + r for r in EXPECTED)
    assert m.days == 8
    assert m.total_return == pytest.approx(growth - 1)
    assert m.cagr == pytest.approx(growth ** (252 / 8) - 1)
    assert m.sharpe == pytest.approx(statistics.mean(EXPECTED) / statistics.stdev(EXPECTED) * math.sqrt(252))
    eq = [1.0]
    for r in EXPECTED:
        eq.append(eq[-1] * (1 + r))
    peak = 1.2076911            # after bar 2
    trough = peak * 0.999 ** 3  # bars 3-5 each lose 10 bps
    assert eq[3] == pytest.approx(peak) and eq[6] == pytest.approx(trough)
    assert m.max_drawdown == pytest.approx(trough / peak - 1)
    assert m.max_drawdown < 0
    assert m.trades == 2
    assert m.win_rate == 0.5
    assert m.profit_factor == pytest.approx((0.999 * 1.1 * 1.099 - 1) / (1 - 0.999 ** 2))
    assert m.exposure == pytest.approx(5 / 8)                # held on bars 1, 2, 4, 6, 7 (incl. the open one)
    assert m.avg_hold_days == pytest.approx(1.5)
    # without the position, exposure comes from completed trades only (2 + 1 bars of 8)
    assert metrics(ret, trades).exposure == pytest.approx(3 / 8)


def test_no_trades():
    bars = bars_from_close([100, 101, 99, 102, 98])
    ret, trades = simulate(bars, np.zeros(5), COSTS)
    assert trades == [] and (ret == 0).all()
    m = metrics(ret, trades, np.zeros(5))
    assert (m.total_return, m.cagr, m.sharpe, m.max_drawdown, m.trades) == (0, 0, 0, 0, 0)
    assert (m.win_rate, m.profit_factor, m.exposure, m.avg_hold_days, m.days) == (0, 0, 0, 0, 5)
    assert not math.isnan(m.sharpe)


def test_open_position_at_end_counts_returns_not_trade():
    bars = bars_from_close([100, 100, 110, 121])
    ret, trades = simulate(bars, [0, 1, 1, 1], COSTS)
    assert trades == []
    np.testing.assert_allclose(ret.to_numpy(), [0, -0.001, 0.1, 0.1])
    m = metrics(ret, trades, [0, 1, 1, 1])
    assert m.total_return == pytest.approx(0.999 * 1.1 * 1.1 - 1)
    assert m.trades == 0 and m.exposure == 0.5


def test_all_zero_returns_sharpe_zero():
    m = metrics(pd.Series([0.0] * 50), [])
    assert m.sharpe == 0.0 and m.max_drawdown == 0.0 and m.cagr == 0.0
    assert metrics(pd.Series([], dtype=float), []).days == 0


def test_profit_factor_cap_and_losses_only():
    wins = [Trade(date(2024, 1, 1), date(2024, 1, 2), 0.05, 1)]
    assert metrics(pd.Series([0.0, 0.05]), wins).profit_factor == PROFIT_FACTOR_CAP
    losses = [Trade(date(2024, 1, 1), date(2024, 1, 2), -0.05, 1)]
    m = metrics(pd.Series([0.0, -0.05]), losses)
    assert m.profit_factor == 0.0 and m.win_rate == 0.0


def test_max_drawdown_includes_starting_capital():
    assert max_drawdown([-0.1, 0.05]) == pytest.approx(-0.1)
    assert max_drawdown([0.1, -0.5, 0.2]) == pytest.approx(-0.5)
    assert max_drawdown([0.01, 0.02]) == 0.0


def test_position_series_aligns_and_nans_are_flat():
    bars = bars_from_close([100, 110, 121])
    pos = pd.Series([np.nan, 1.0], index=bars.index[:2])     # bar 2 missing -> flat
    ret, trades = simulate(bars, pos, Costs(0, 0))
    np.testing.assert_allclose(ret.to_numpy(), [0, 0, 0.1])
    assert len(trades) == 1 and trades[0].bars_held == 1
