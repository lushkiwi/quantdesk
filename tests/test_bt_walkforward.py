"""Walk-forward: fold layout, embargo, train-only selection, OOS stitching, buy-and-hold, refit."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantdesk.backtest.engine import metrics, simulate
from quantdesk.backtest.stats import sharpe
from quantdesk.backtest.walkforward import (_decay_ratio, bars_since_entry, make_folds, walk_forward,
                                            walk_forward_detail)
from quantdesk.config import Costs, Screen
from quantdesk.strategies.library import TEMPLATES

COSTS = Costs(fee_bps=1.0, slippage_bps=5.0)
SCREEN = Screen(train_bars=300, test_bars=100)


def make_bars(seed: int, n: int = 1500, mu: float = 0.0003, sd: float = 0.012) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2016-01-04", periods=n)
    c = 100 * np.exp(np.cumsum(rng.normal(mu, sd, n)))
    h = c * (1 + np.abs(rng.normal(0, 0.004, n)))
    lo = c * (1 - np.abs(rng.normal(0, 0.004, n)))
    return pd.DataFrame({"open": c, "high": h, "low": lo, "close": c, "volume": 1e6}, index=idx)


def test_make_folds_layout():
    folds = make_folds(n_bars=1000, train_bars=300, test_bars=100, embargo=50, start=50)
    assert len(folds) == 6                                       # tests start at 400, 500, ..., 900
    for k, f in enumerate(folds):
        assert f.train_end - f.train_start == 300
        assert f.test_start >= f.train_end + 50                  # embargo gap after the last train bar
        assert f.test_start == f.train_end + 50
        assert f.train_start == 50 + 100 * k
        assert f.test_end <= 1000
    for a, b in zip(folds, folds[1:]):
        assert a.test_end == b.test_start                        # contiguous, never overlapping
    assert folds[-1].test_end == 1000
    partial = make_folds(n_bars=1030, train_bars=300, test_bars=100, embargo=50, start=50)
    assert partial[-1].test_start == 1000 and partial[-1].test_end == 1030
    assert make_folds(n_bars=300, train_bars=300, test_bars=100, embargo=50) == []


@pytest.mark.parametrize("name", ["trend_sma", "tsmom", "donchian_breakout", "pullback_in_trend"])
def test_detail_invariants(name):
    t = TEMPLATES[name]
    bars = make_bars(3)
    d = walk_forward_detail("X", bars, t, {}, COSTS, SCREEN, n_trials=27, sr_std=0.02)
    emb = t.max_lookback()
    assert d.result.embargo_bars == emb and d.result.folds == len(d.folds) > 0
    assert d.folds[0].train_start == emb                         # every grid point is warm in the first train
    for f in d.folds:
        assert f.test_start >= f.train_end + emb
    # OOS covers exactly the union of test windows, in order, once
    test_idx = np.concatenate([np.arange(f.test_start, f.test_end) for f in d.folds])
    assert len(set(test_idx)) == len(test_idx)
    assert d.oos_returns.index.equals(bars.index[test_idx])
    assert d.result.oos.days == len(test_idx)
    assert d.result.oos_start == bars.index[test_idx[0]].date()
    assert d.result.oos_end == bars.index[test_idx[-1]].date() == bars.index[-1].date()
    # inside each test window the position is the chosen grid point's signal
    for f, p in zip(d.folds, d.fold_params):
        sig = t.signal(bars, p).to_numpy()
        np.testing.assert_array_equal(d.oos_position.loc[bars.index[f.test_start:f.test_end]].to_numpy(),
                                      sig[f.test_start:f.test_end])
    # stitched returns are one simulation of the stitched position (starts flat, boundary changes cost)
    oos_bars = bars.loc[d.oos_returns.index]
    ret, trades = simulate(oos_bars, d.oos_position, COSTS)
    pd.testing.assert_series_equal(ret, d.oos_returns)
    assert d.result.oos == metrics(ret, trades, d.oos_position)


def test_selection_uses_train_window_only():
    t = TEMPLATES["trend_sma"]
    bars = make_bars(5)
    base = walk_forward_detail("X", bars, t, {}, COSTS, SCREEN, 27, 0.02)
    grid = t.grid_points()
    rng = np.random.default_rng(9)
    for k, f in enumerate(base.folds):
        # independent re-derivation: best Sharpe of the train slice simulated on its own
        srs = [sharpe(simulate(bars.iloc[f.train_start:f.train_end],
                               t.signal(bars, p).iloc[f.train_start:f.train_end], COSTS)[0]) for p in grid]
        assert base.fold_params[k] == grid[int(np.argmax(srs))]
        # scramble every bar from the end of train onward: this fold's choice must not move
        alt = bars.copy()
        tail = alt.iloc[f.train_end:].to_numpy()
        alt.iloc[f.train_end:] = tail * rng.uniform(0.3, 3.0, size=(len(tail), 1))
        moved = walk_forward_detail("X", alt, t, {}, COSTS, SCREEN, 27, 0.02)
        assert moved.folds[k] == f
        assert moved.fold_params[k] == base.fold_params[k]


def test_buy_and_hold_same_days_same_costs():
    t = TEMPLATES["tsmom"]
    bars = make_bars(7)
    d = walk_forward_detail("X", bars, t, {}, COSTS, SCREEN, 27, 0.02)
    bh = d.buy_hold_returns
    assert bh.index.equals(d.oos_returns.index)
    c = bars["close"].loc[bh.index].to_numpy()
    cost = 6e-4
    assert bh.iloc[0] == pytest.approx(-cost)                    # one entry at the first OOS close
    np.testing.assert_allclose(bh.iloc[1:].to_numpy(), c[1:] / c[:-1] - 1)
    m = d.result.buy_hold_oos
    assert m.total_return == pytest.approx((1 - cost) * c[-1] / c[0] - 1)
    assert m.trades == 0 and m.days == d.result.oos.days
    assert m.exposure == pytest.approx((len(c) - 1) / len(c))


def test_refit_current_params_and_position():
    t = TEMPLATES["donchian_breakout"]
    bars = make_bars(11)
    d = walk_forward_detail("X", bars, t, {}, COSTS, SCREEN, 27, 0.02)
    n = len(bars)
    assert d.refit_window == (n - SCREEN.train_bars, n)
    grid = t.grid_points()
    srs = [sharpe(simulate(bars.iloc[-SCREEN.train_bars:], t.signal(bars, p).iloc[-SCREEN.train_bars:], COSTS)[0])
           for p in grid]
    best = grid[int(np.argmax(srs))]
    assert d.result.current_params == {k: float(v) for k, v in best.items()}
    sig = t.signal(bars, d.result.current_params).to_numpy()   # float params work
    assert d.result.current_position == sig[-1]
    assert d.result.bars_since_entry == bars_since_entry(sig)
    if sig[-1] == 1:
        k = d.result.bars_since_entry
        assert sig[n - 1 - k:].all() and (n - 1 - k == 0 or sig[n - 2 - k] == 0)
    else:
        assert d.result.bars_since_entry is None


def test_bars_since_entry_helper():
    assert bars_since_entry(np.array([0, 0, 1])) == 0
    assert bars_since_entry(np.array([0, 1, 1, 1])) == 2
    assert bars_since_entry(np.array([1, 0, 1, 1])) == 1
    assert bars_since_entry(np.array([1, 1])) == 1
    assert bars_since_entry(np.array([1, 1, 0])) is None
    assert bars_since_entry(np.array([])) is None


def test_decay_ratio():
    older = [0.1, 0.0]          # +10%
    recent = [0.05, 0.0]        # +5%
    assert _decay_ratio(np.array(older + recent)) == pytest.approx(0.5)
    assert _decay_ratio(np.array([0.0, 0.0, 0.1, 0.1])) is None
    assert _decay_ratio(np.array([0.1])) is None


def test_result_fields_and_short_history():
    t = TEMPLATES["trend_sma"]
    bars = make_bars(13)
    r = walk_forward("ABC", bars, t, {}, COSTS, SCREEN, n_trials=27, sr_std=0.02)
    assert r.symbol == "ABC" and r.template == "trend_sma" and r.n_trials == 27
    assert r.sharpe_trials_std == 0.02 and r.fees_bps == 6.0
    assert 0 <= r.deflated_sharpe <= r.psr <= 1
    short = walk_forward("ABC", bars.iloc[:400], t, {}, COSTS, SCREEN, 27, 0.02)
    assert short.folds == 0 and short.oos.days == 0 and short.deflated_sharpe == 0.0
    assert short.oos_start is None and short.current_params      # refit still runs on what there is


def test_trend_series_positive_oos_for_trend_templates():
    """Regime-switching trends (long bull runs, sharp bear runs): trend templates make money out of sample."""
    rng = np.random.default_rng(42)
    n, mu = 2600, np.empty(2600)
    i, up = 0, True
    while i < n:
        span = int(rng.integers(250, 450)) if up else int(rng.integers(100, 200))
        mu[i:i + span] = 0.0012 if up else -0.0015
        i, up = i + span, not up
    c = 100 * np.exp(np.cumsum(mu + rng.normal(0, 0.01, n)))
    idx = pd.bdate_range("2015-01-02", periods=n)
    bars = pd.DataFrame({"open": c, "high": c * 1.003, "low": c * 0.997, "close": c, "volume": 1e6}, index=idx)
    scr = Screen()
    for name in ("trend_sma", "tsmom", "donchian_breakout"):
        r = walk_forward("T", bars, TEMPLATES[name], {}, COSTS, scr, 27, 0.02)
        assert r.oos.sharpe > 0.3, (name, r.oos.sharpe)
        assert r.oos.trades >= 1
