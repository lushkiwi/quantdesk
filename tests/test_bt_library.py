"""Strategy templates: no look-ahead, hand-checked signal rules, PEAD timing."""
from __future__ import annotations

import zlib

import numpy as np
import pandas as pd
import pytest

from quantdesk.strategies.library import TEMPLATES, Template, rsi_wilder, sma, total_trials
from quantdesk.types import EarningsEvent


def make_bars(seed: int, n: int = 900, mu: float = 0.0003, sd: float = 0.015) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2018-01-02", periods=n)
    c = 100 * np.exp(np.cumsum(rng.normal(mu, sd, n)))
    o = c * (1 + rng.normal(0, 0.003, n))
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.005, n)))
    lo = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.005, n)))
    return pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "volume": 1e6}, index=idx)


def make_ctx(bars: pd.DataFrame, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    bench = make_bars(seed + 100, n=len(bars) + 30)
    bench.index = pd.bdate_range(bars.index[0], periods=len(bench))
    report_days = bars.index[20::45]
    earnings = [EarningsEvent(date=d.date(), surprise_pct=float(s))
                for d, s in zip(report_days, rng.normal(4, 4, len(report_days)))]
    return {"bench": bench, "earnings": earnings}


ALL_POINTS = [(name, p) for name, t in TEMPLATES.items() for p in t.grid_points()]


def test_registry_and_grid_sizes():
    assert list(TEMPLATES) == ["trend_sma", "tsmom", "donchian_breakout", "rel_strength", "pullback_in_trend", "pead"]
    sizes = {k: len(t.grid_points()) for k, t in TEMPLATES.items()}
    assert sizes == {"trend_sma": 4, "tsmom": 3, "donchian_breakout": 4, "rel_strength": 4,
                     "pullback_in_trend": 8, "pead": 4}
    assert total_trials() == 27
    for t in TEMPLATES.values():
        assert t.description and t.evidence


def truncation_mismatches(t_: Template, params: dict, bars: pd.DataFrame, ctx: dict, cuts) -> int:
    """Number of (cut, bar <= cut) pairs where the truncated-series signal differs from the full-series one."""
    full = t_.signal(bars, params, ctx)
    bad = 0
    for cut in cuts:
        trunc_bars = bars.iloc[:cut + 1]
        cut_day = trunc_bars.index[-1]
        trunc_ctx = {"bench": ctx["bench"].loc[:cut_day],
                     "earnings": [e for e in ctx["earnings"] if pd.Timestamp(e.date) <= cut_day]}
        for c in (ctx, trunc_ctx):   # full future context or truncated context must not matter
            part = t_.signal(trunc_bars, params, c)
            assert part.index.equals(trunc_bars.index)
            bad += int((part.to_numpy() != full.iloc[:cut + 1].to_numpy()).sum())
    return bad


@pytest.mark.parametrize("name,params", ALL_POINTS, ids=[f"{n}-{p}" for n, p in ALL_POINTS])
def test_no_lookahead_truncation(name, params):
    """Signal on the full series == signal on the series truncated at t, on every bar <= t."""
    t_ = TEMPLATES[name]
    bars = make_bars(1)
    ctx = make_ctx(bars)
    full = t_.signal(bars, params, ctx)
    assert set(full.unique()) <= {0, 1}
    assert full.index.equals(bars.index)
    assert full.sum() > 0, "grid point never trades on the fixture; the check would be vacuous"
    rng = np.random.default_rng(zlib.crc32(f"{name}{sorted(params.items())}".encode()))
    cuts = list(rng.integers(1, len(bars) - 1, size=12)) + [len(bars) - 2]
    assert truncation_mismatches(t_, params, bars, ctx, cuts) == 0


def test_lookahead_harness_catches_a_leak():
    """A template that peeks one bar ahead must fail the same truncation check."""
    leaky = Template("leaky", "peeks at tomorrow", "none", {"k": [1]}, lambda p: 1,
                     lambda bars, p, ctx: (bars["close"].shift(-1) > bars["close"]).astype(int))
    bars = make_bars(1)
    assert truncation_mismatches(leaky, {"k": 1}, bars, make_ctx(bars), [100, 300, 500]) > 0


@pytest.mark.parametrize("name,params", ALL_POINTS, ids=[f"{n}-{p}" for n, p in ALL_POINTS])
def test_future_rows_do_not_change_past(name, params):
    """Shuffle and scramble every row after t (bars, benchmark, earnings): signals up to t are unchanged."""
    t_ = TEMPLATES[name]
    bars = make_bars(2)
    ctx = make_ctx(bars, seed=11)
    full = t_.signal(bars, params, ctx)
    rng = np.random.default_rng(5)
    for cut in (250, 400, 640, 820):
        alt = bars.copy()
        future = alt.iloc[cut + 1:].to_numpy()
        perm = rng.permutation(len(future))
        alt.iloc[cut + 1:] = future[perm] * rng.uniform(0.5, 1.5, size=(len(future), 1))
        alt_bench = ctx["bench"].copy()
        bcut = alt_bench.index.searchsorted(bars.index[cut], side="right")
        alt_bench.iloc[bcut:] = alt_bench.iloc[bcut:].to_numpy() * rng.uniform(0.3, 3.0, size=(len(alt_bench) - bcut, 1))
        alt_earn = [e if pd.Timestamp(e.date) <= bars.index[cut]
                    else EarningsEvent(date=e.date, surprise_pct=float(rng.normal(0, 20)))
                    for e in ctx["earnings"]]
        alt_earn.append(EarningsEvent(date=bars.index[cut].date(), surprise_pct=50.0))   # known after close t
        sig = t_.signal(alt, params, {"bench": alt_bench, "earnings": alt_earn})
        pd.testing.assert_series_equal(sig.iloc[:cut + 1], full.iloc[:cut + 1], check_names=False)


def test_indicators():
    s = pd.Series([1.0, 2, 3, 4, 5])
    assert sma(s, 3).tolist()[2:] == [2.0, 3.0, 4.0]
    assert np.isnan(sma(s, 3).iloc[1])
    # Wilder RSI by hand, n=2: changes +2, -1, +1, +2
    c = pd.Series([10.0, 12, 11, 12, 14])
    r = rsi_wilder(c, 2)
    assert r.iloc[:2].isna().all()
    ag, al = (2 + 0) / 2, (0 + 1) / 2                       # seed at bar 2
    assert r.iloc[2] == pytest.approx(100 - 100 / (1 + ag / al))
    ag, al = ag / 2 + 1 / 2, al / 2                          # bar 3: +1
    assert r.iloc[3] == pytest.approx(100 - 100 / (1 + ag / al))
    ag, al = ag / 2 + 2 / 2, al / 2                          # bar 4: +2
    assert r.iloc[4] == pytest.approx(100 - 100 / (1 + ag / al))
    assert rsi_wilder(pd.Series([1.0, 2, 3, 4]), 2).iloc[-1] == 100.0


def _bars_from_close(close, high=None, low=None):
    c = np.asarray(close, dtype=float)
    idx = pd.bdate_range("2020-01-01", periods=c.size)
    h = c if high is None else np.asarray(high, float)
    lo = c if low is None else np.asarray(low, float)
    return pd.DataFrame({"open": c, "high": h, "low": lo, "close": c, "volume": 1.0}, index=idx)


def test_donchian_hand_example():
    t = TEMPLATES["donchian_breakout"]
    bars = _bars_from_close([10, 11, 10, 10.5, 12, 11.5, 9, 9.5, 13])   # high = low = close
    sig = t.signal(bars, {"entry": 3, "exit": 2}).tolist()
    # bar 3: 10.5 vs max(10, 11, 10) = 11 -> flat. bar 4: 12 > max(11, 10, 10.5) -> enter.
    # bar 5: 11.5 vs min(10.5, 12) -> hold. bar 6: 9 < min(12, 11.5) -> exit.
    # bar 7: 9.5 vs max(12, 11.5, 9) -> flat. bar 8: 13 > max(11.5, 9, 9.5) -> enter.
    assert sig == [0, 0, 0, 0, 1, 1, 0, 0, 1]


def test_trend_and_tsmom_hand_rules():
    close = np.r_[np.linspace(100, 80, 150), np.linspace(80, 140, 150)]
    bars = _bars_from_close(close)
    s = TEMPLATES["trend_sma"].signal(bars, {"fast": 20, "slow": 100})
    c = bars["close"]
    expected = ((c > c.rolling(100).mean()) & (c.rolling(20).mean() > c.rolling(100).mean())).astype(int)
    assert s.tolist() == expected.tolist()
    assert s.iloc[:100].sum() == 0 and s.iloc[-1] == 1
    m = TEMPLATES["tsmom"].signal(bars, {"lookback": 63})
    assert m.iloc[:63].sum() == 0
    assert m.tolist() == (c / c.shift(63) > 1).astype(int).tolist()


def test_pullback_entry_and_exits():
    t = TEMPLATES["pullback_in_trend"]
    up = list(np.linspace(100, 200, 230))            # close > SMA200, RSI(2) = 100 all the way up
    # Dip at bar 230: RSI(2) ~ 4 -> enter. Flat at 175 never closes above SMA5 -> max_hold exit at bar 235
    # (held bars 230..234), no same-bar re-entry, re-entry at 236 (RSI is frozen low while price is flat).
    sig = t.signal(_bars_from_close(up + [190, 180, 175] + [175.0] * 12),
                   {"rsi_len": 2, "entry_rsi": 25, "max_hold": 5}).tolist()
    assert sum(sig[:230]) == 0
    assert sig[230:] == [1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0, 1, 1, 1]
    # A close above SMA5 (200 at bar 233) exits on that bar.
    sig2 = t.signal(_bars_from_close(up + [190, 180, 175, 200]),
                    {"rsi_len": 2, "entry_rsi": 25, "max_hold": 10}).tolist()
    assert sig2[230:] == [1, 1, 1, 0] and sum(sig2) == 3


def test_pead_timing_and_rules():
    t = TEMPLATES["pead"]
    close = [100, 101, 102, 101, 103, 104, 103, 105, 106, 107, 108, 109]
    bars = _bars_from_close(close)
    d = bars.index
    p = {"min_surprise": 2, "hold": 3}
    assert t.signal(bars, p, {}).sum() == 0
    assert t.signal(bars, p, {"earnings": []}).sum() == 0
    # report on bar 3 (101); next day bar 4 is up (103 > 101) -> long at closes 4,5,6
    ev = [EarningsEvent(date=d[3].date(), surprise_pct=5.0)]
    assert t.signal(bars, p, {"earnings": ev}).tolist() == [0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0]
    # next day down -> nothing (report on bar 2: bar 3 is 101 < 102)
    ev = [EarningsEvent(date=d[2].date(), surprise_pct=5.0)]
    assert t.signal(bars, p, {"earnings": ev}).sum() == 0
    # surprise below threshold or missing -> nothing
    ev = [EarningsEvent(date=d[3].date(), surprise_pct=1.9), EarningsEvent(date=d[3].date(), surprise_pct=None)]
    assert t.signal(bars, p, {"earnings": ev}).sum() == 0
    # weekend report date: next trading day is the Monday bar
    sat = (d[4] + pd.offsets.Week(weekday=5))
    k = int(d.searchsorted(sat, side="right"))
    ev = [EarningsEvent(date=sat.date(), surprise_pct=3.0)]
    sig = t.signal(bars, p, {"earnings": ev}).tolist()
    assert d[k].weekday() == 0 and close[k] > close[k - 1]
    assert sig[k:k + 3] == [1, 1, 1] and sum(sig) == 3
    # report on the last bar: no next day yet -> nothing
    ev = [EarningsEvent(date=d[-1].date(), surprise_pct=9.0)]
    assert t.signal(bars, p, {"earnings": ev}).sum() == 0
    # dict events are accepted
    assert t.signal(bars, p, {"earnings": [{"date": d[3].date(), "surprise_pct": 5.0}]}).sum() == 3


def test_rel_strength_needs_bench_and_float_params():
    bars = make_bars(3)
    t = TEMPLATES["rel_strength"]
    assert t.signal(bars, {"lookback": 63, "trend": 50}, {}).sum() == 0
    same = t.signal(bars, {"lookback": 63, "trend": 50}, {"bench": bars})
    assert same.sum() == 0                                   # the benchmark vs itself never outperforms
    ctx = make_ctx(bars)
    a = t.signal(bars, {"lookback": 63, "trend": 50}, ctx)
    b = t.signal(bars, {"lookback": 63.0, "trend": 50.0}, ctx)   # floats from BacktestResult.current_params
    assert a.equals(b) and a.sum() > 0


def test_lookbacks():
    assert TEMPLATES["trend_sma"].max_lookback() == 200
    assert TEMPLATES["tsmom"].max_lookback() == 252
    assert TEMPLATES["donchian_breakout"].max_lookback() == 55
    assert TEMPLATES["rel_strength"].max_lookback() == 200
    assert TEMPLATES["pullback_in_trend"].max_lookback() == 200
    assert TEMPLATES["pead"].max_lookback() == 42
