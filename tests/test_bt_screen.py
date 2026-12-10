"""Screen: candidate rule, determinism, reasons, noise guard, speed."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest

import quantdesk.backtest.screen as screen_mod
from quantdesk.backtest.engine import close_returns, cost_rate, strategy_returns
from quantdesk.backtest.screen import evaluate_result, screen_symbol
from quantdesk.backtest.stats import psr, sharpe
from quantdesk.config import Screen, Settings
from quantdesk.strategies.library import TEMPLATES
from quantdesk.types import BacktestResult, EarningsEvent, Metrics

SETTINGS = Settings(universe=("X",))


def random_walk(seed: int, n: int = 2500, mu: float = 0.0, sd: float = 0.015) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-02", periods=n)
    c = 100 * np.exp(np.cumsum(rng.normal(mu, sd, n)))
    h = c * (1 + np.abs(rng.normal(0, 0.005, n)))
    lo = c * (1 - np.abs(rng.normal(0, 0.005, n)))
    return pd.DataFrame({"open": c, "high": h, "low": lo, "close": c, "volume": 1e6}, index=idx)


def noise_ctx(bars: pd.DataFrame, seed: int) -> dict:
    rng = np.random.default_rng(seed + 5000)
    earn = [EarningsEvent(date=d.date(), surprise_pct=float(s))
            for d, s in zip(bars.index[10::63], rng.normal(3, 5, 60))]
    return {"bench": random_walk(seed + 1000, n=len(bars)), "earnings": earn}


def result(**kw) -> BacktestResult:
    oos = Metrics(sharpe=kw.pop("sharpe", 1.0), trades=kw.pop("trades", 12))
    base = dict(symbol="X", template=kw.pop("template", "tsmom"), oos=oos, buy_hold_oos=Metrics(), folds=10,
                embargo_bars=252, n_trials=27, deflated_sharpe=0.7, current_position=1, bars_since_entry=2,
                current_params={"lookback": 63.0})
    base.update(kw)
    return BacktestResult(**base)


def test_candidate_rule_boundaries():
    s = Screen(min_oos_trades=10, min_deflated_sharpe=0.5, min_oos_sharpe=0.3, fresh_entry_bars=5)
    assert evaluate_result(result(), s)[0]
    assert evaluate_result(result(sharpe=0.3, deflated_sharpe=0.5, trades=10, bars_since_entry=5), s)[0]
    assert evaluate_result(result(bars_since_entry=0), s)[0]
    for bad in (dict(sharpe=0.299), dict(deflated_sharpe=0.499), dict(trades=9), dict(bars_since_entry=6),
                dict(current_position=0, bars_since_entry=None), dict(bars_since_entry=None)):
        ok, why = evaluate_result(result(**bad), s)
        assert not ok and "FAIL" in why and "\n" not in why


def test_best_is_highest_deflated_passing(monkeypatch):
    canned = {
        "trend_sma": result(template="trend_sma", deflated_sharpe=0.6),
        "tsmom": result(template="tsmom", deflated_sharpe=0.95, bars_since_entry=9),     # stale entry
        "donchian_breakout": result(template="donchian_breakout", deflated_sharpe=0.8),
        "rel_strength": result(template="rel_strength", deflated_sharpe=0.99, trades=3),  # too few trades
        "pullback_in_trend": result(template="pullback_in_trend", deflated_sharpe=0.7),
        "pead": result(template="pead", deflated_sharpe=0.2),
    }
    monkeypatch.setattr(screen_mod, "walk_forward", lambda sym, bars, t, *a, **k: canned[t.name])
    r = screen_symbol("X", random_walk(0, n=600), {}, SETTINGS)
    assert r.candidate and r.best == "donchian_breakout"
    assert [x.template for x in r.results] == list(TEMPLATES)
    passes = [line.split(":")[0] for line in r.reasons if ": PASS" in line]
    assert passes == ["trend_sma", "donchian_breakout", "pullback_in_trend"]
    monkeypatch.setattr(screen_mod, "walk_forward",
                        lambda sym, bars, t, *a, **k: canned[t.name].model_copy(update={"current_position": 0}))
    r = screen_symbol("X", random_walk(0, n=600), {}, SETTINGS)
    assert not r.candidate and r.best is None


def test_screen_deterministic_reasons_and_trials():
    bars = random_walk(3, n=2000, mu=0.0003)
    ctx = noise_ctx(bars, 3)
    a = screen_symbol("X", bars, ctx, SETTINGS)
    b = screen_symbol("X", bars, ctx, SETTINGS)
    assert a.model_dump() == b.model_dump()
    assert a.as_of == bars.index[-1].date()
    assert len(a.reasons) == len(TEMPLATES)
    for line, name in zip(a.reasons, TEMPLATES):
        assert line.startswith(name + ": ") and "\n" not in line
    # n_trials = total grid size; sr_std = std of per-period full-sample trial Sharpes on a common window
    assert all(r.n_trials == 27 for r in a.results)
    start = max(t.max_lookback() for t in TEMPLATES.values())
    rr = close_returns(bars["close"].to_numpy())[start:]
    srs = [sharpe(strategy_returns(rr, t.signal(bars, p, ctx).to_numpy()[start:], cost_rate(SETTINGS.costs)),
                  annualize=False) for t in TEMPLATES.values() for p in t.grid_points()]
    assert a.results[0].sharpe_trials_std == pytest.approx(np.std(srs, ddof=1))
    assert len({r.sharpe_trials_std for r in a.results}) == 1


def test_psr_is_calibrated_on_noise():
    """On zero-mean iid returns PSR(0) is ~uniform: about 5% of series exceed 0.95."""
    rng = np.random.default_rng(123)
    vals = np.array([psr(rng.normal(0, 0.01, 1000)) for _ in range(1000)])
    assert 0.03 <= (vals >= 0.95).mean() <= 0.07
    assert abs(vals.mean() - 0.5) < 0.03


def test_random_walks_rarely_flag_candidates(capsys):
    n, cands, stat_pass = 20, 0, 0
    sc = SETTINGS.screen
    for seed in range(n):
        bars = random_walk(seed)
        r = screen_symbol("RW", bars, noise_ctx(bars, seed), SETTINGS)
        cands += r.candidate
        stat_pass += any(x.oos.sharpe >= sc.min_oos_sharpe and x.deflated_sharpe >= sc.min_deflated_sharpe
                         and x.oos.trades >= sc.min_oos_trades for x in r.results)
    with capsys.disabled():
        print(f"\nrandom walks: candidate rate {cands}/{n}, statistical legs passed {stat_pass}/{n}")
    assert cands / n <= 0.10
    assert stat_pass / n < 0.5


def test_trending_series_screen_finds_trend():
    rng = np.random.default_rng(42)
    n, mu = 2600, np.empty(2600)
    i, up = 0, True
    while i < n:
        span = int(rng.integers(250, 450)) if up else int(rng.integers(100, 200))
        mu[i:i + span] = 0.0012 if up else -0.0015
        i, up = i + span, not up
    c = 100 * np.exp(np.cumsum(mu + rng.normal(0, 0.01, n)))
    bars = pd.DataFrame({"open": c, "high": c * 1.003, "low": c * 0.997, "close": c, "volume": 1e6},
                        index=pd.bdate_range("2015-01-02", periods=n))
    r = screen_symbol("T", bars, {}, SETTINGS)
    by = {x.template: x for x in r.results}
    for name in ("trend_sma", "tsmom", "donchian_breakout"):
        assert by[name].oos.sharpe > 0.3
    assert max(by[k].deflated_sharpe for k in ("trend_sma", "tsmom", "donchian_breakout")) > 0.5


def test_screen_speed(capsys):
    bars = random_walk(77, n=2700, mu=0.0003)
    ctx = noise_ctx(bars, 77)
    t0 = time.perf_counter()
    screen_symbol("X", bars, ctx, SETTINGS)
    dt = time.perf_counter() - t0
    with capsys.disabled():
        print(f"\nscreen_symbol, 2700 bars, {len(TEMPLATES)} templates / 27 trials: {dt * 1000:.0f} ms")
    assert dt < 5.0


def test_empty_bars_raise():
    with pytest.raises(ValueError):
        screen_symbol("X", random_walk(0).iloc[:0], {}, SETTINGS)
