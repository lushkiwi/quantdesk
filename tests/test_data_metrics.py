import math

import numpy as np
import pandas as pd
import pytest

from quantdesk.data.metrics import (BENCH_KEYS, METRIC_KEYS, atr, compute_metrics, ema, max_drawdown, rsi, sma,
                                    true_range)


def _s(values):
    return pd.Series(values, index=pd.bdate_range("2026-01-05", periods=len(values)), dtype=float)


def _bars_from_close(close: np.ndarray, start="2025-01-02", volume=1_000_000.0) -> pd.DataFrame:
    idx = pd.bdate_range(start, periods=len(close))
    return pd.DataFrame({"open": close, "high": close * 1.01, "low": close * 0.99, "close": close,
                         "volume": volume}, index=idx)


def _random_bars(n: int, seed: int = 1, start="2025-01-02") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 * np.cumprod(1 + rng.normal(0.0005, 0.015, n))
    return _bars_from_close(close, start)


def test_sma_hand_computed():
    out = sma(_s([1, 2, 3, 4, 5]), 3)
    assert out.isna().tolist() == [True, True, False, False, False]
    assert out.iloc[2:].tolist() == [2.0, 3.0, 4.0]


def test_ema_hand_computed():
    # span 3 -> alpha 0.5, seeded at the first value: 1, 1.5, 2.25, 3.125, 4.0625
    out = ema(_s([1, 2, 3, 4, 5]), 3)
    assert out.iloc[:2].isna().all()
    assert out.iloc[2:].tolist() == pytest.approx([2.25, 3.125, 4.0625])


def test_rsi_wilder_hand_computed():
    # deltas +1 +1 -1 +2 -1; seed (n=3) gain 2/3 loss 1/3 -> RS 2 -> 66.667
    # next: gain (2/3*2+2)/3=10/9, loss (1/3*2)/3=2/9 -> RS 5 -> 83.333
    # next: gain 20/27, loss 13/27 -> RS 20/13 -> 100 - 1300/33 = 60.606
    out = rsi(_s([10, 11, 12, 11, 13, 12]), 3)
    assert out.iloc[:3].isna().all()
    assert out.iloc[3:].tolist() == pytest.approx([200 / 3, 250 / 3, 100 - 1300 / 33])


def test_rsi_edge_cases():
    assert rsi(_s(range(1, 21)), 14).iloc[-1] == 100.0
    assert rsi(_s([5.0] * 20), 14).iloc[-1] == 50.0
    assert rsi(_s(range(20, 0, -1)), 14).iloc[-1] == 0.0


def test_atr_wilder_hand_computed():
    bars = pd.DataFrame({
        "high": [10, 11, 13, 11, 14], "low": [8, 9, 11, 10, 13], "close": [9, 10.5, 12, 10.5, 13.5],
    }, index=pd.bdate_range("2026-01-05", periods=5), dtype=float)
    bars["open"] = bars["close"]
    bars["volume"] = 1.0
    # TR: 2 (h-l, no prev close), 2, max(2, 2.5, 0.5)=2.5, max(1, 1, 2)=2, max(1, 3.5, 2.5)=3.5
    assert true_range(bars).tolist() == [2, 2, 2.5, 2, 3.5]
    out = atr(bars, 3)
    assert out.iloc[:2].isna().all()
    assert out.iloc[2:].tolist() == pytest.approx([6.5 / 3, 19 / 9, 69.5 / 27])


def test_indicators_have_no_look_ahead():
    bars = _random_bars(120)
    full_rsi, full_atr, full_sma = rsi(bars["close"]), atr(bars), sma(bars["close"], 20)
    for k in (30, 60, 119):
        head = bars.iloc[:k]
        pd.testing.assert_series_equal(rsi(head["close"]), full_rsi.iloc[:k])
        pd.testing.assert_series_equal(atr(head), full_atr.iloc[:k])
        pd.testing.assert_series_equal(sma(head["close"], 20), full_sma.iloc[:k])


def test_max_drawdown():
    assert max_drawdown(_s([100, 120, 90, 130, 117])) == pytest.approx(-0.25)
    assert max_drawdown(_s([1, 2, 3])) == 0.0


def test_compute_metrics_full_history_has_every_key_and_no_nan():
    bars = _random_bars(300)
    m = compute_metrics(bars, bars)
    assert set(m) == set(METRIC_KEYS) | set(BENCH_KEYS)
    assert all(isinstance(v, float) and math.isfinite(v) for v in m.values())
    c = bars["close"]
    assert m["last_close"] == c.iloc[-1]
    assert m["ret_5d"] == pytest.approx(c.iloc[-1] / c.iloc[-6] - 1)
    assert m["sma200"] == pytest.approx(c.iloc[-200:].mean())
    assert m["atr14_pct"] == pytest.approx(100 * m["atr14"] / m["last_close"])   # percent, per the _pct rule
    assert m["high_52w"] == pytest.approx(bars["high"].iloc[-252:].max())
    assert m["adv20_usd"] == pytest.approx((c * bars["volume"]).iloc[-20:].mean())
    assert m["vol20_ann"] == pytest.approx(c.pct_change().iloc[-20:].std() * math.sqrt(252))
    assert m["max_dd_250"] <= 0
    assert m["rel_ret_60d"] == pytest.approx(0.0)
    assert m["beta_250"] == pytest.approx(1.0)


def test_compute_metrics_short_history_omits_keys():
    m = compute_metrics(_random_bars(100))
    for k in ("ret_250d", "sma200", "vol250_ann", "max_dd_250", "high_52w", "low_52w"):
        assert k not in m
    for k in ("last_close", "ret_60d", "sma50", "rsi14", "atr14", "atr14_pct", "vol20_ann", "adv20_usd"):
        assert k in m
    assert all(math.isfinite(v) for v in m.values())

    tiny = compute_metrics(_random_bars(10))
    assert set(tiny) == {"last_close", "ret_1d", "ret_5d"}
    assert compute_metrics(_random_bars(1)) == {"last_close": pytest.approx(_random_bars(1)["close"].iloc[0])}
    assert compute_metrics(_random_bars(0)) == {}


def test_benchmark_beta_and_relative_return():
    rng = np.random.default_rng(7)
    rb = rng.normal(0, 0.01, 300)
    bench = _bars_from_close(100 * np.cumprod(1 + rb))
    sym = _bars_from_close(50 * np.cumprod(1 + 2 * rb))
    m = compute_metrics(sym, bench)
    assert m["beta_250"] == pytest.approx(2.0)
    expected = (sym["close"].iloc[-1] / sym["close"].iloc[-61] - 1) - (bench["close"].iloc[-1] / bench["close"].iloc[-61] - 1)
    assert m["rel_ret_60d"] == pytest.approx(expected)


def test_benchmark_rows_after_last_bar_are_ignored():
    bench = _random_bars(320, seed=3)
    sym = _random_bars(300, seed=4)
    assert compute_metrics(sym, bench) == compute_metrics(sym, bench.iloc[:300])


def test_benchmark_missing_last_date_omits_relative_keys():
    bench = _random_bars(299, seed=3)
    sym = _random_bars(300, seed=4)
    m = compute_metrics(sym, bench)
    assert "rel_ret_60d" not in m and "beta_250" not in m


def test_short_benchmark_omits_beta_only():
    bench = _random_bars(300, seed=3).iloc[-100:]
    sym = _random_bars(300, seed=4)
    m = compute_metrics(sym, bench)
    assert "rel_ret_60d" in m and "beta_250" not in m
