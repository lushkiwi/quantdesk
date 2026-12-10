"""Strategy templates: small, published, long-only rules with a tiny parameter grid.

Every signal is a pd.Series[int] of 0/1 aligned to the bars, decided at each close: the value at bar t uses only
rows <= t (and earnings reports known by the close of t). Bars before an indicator is defined are 0.
Params may arrive as floats (e.g. BacktestResult.current_params); window lengths are cast to int.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd

from quantdesk.types import EarningsEvent

SignalFn = Callable[[pd.DataFrame, dict, dict], pd.Series]


@dataclass(frozen=True)
class Template:
    name: str
    description: str
    evidence: str
    grid: dict[str, list]
    lookback_fn: Callable[[dict], int] = field(repr=False)
    signal_fn: SignalFn = field(repr=False)

    def lookback(self, params: dict) -> int:
        """Bars of history the signal at bar t reads (t - lookback .. t) before it can be on."""
        return int(self.lookback_fn(params))

    def signal(self, bars: pd.DataFrame, params: dict, ctx: dict | None = None) -> pd.Series:
        s = self.signal_fn(bars, params, ctx or {})
        return s.reindex(bars.index).fillna(0).astype(int).rename(self.name)

    def grid_points(self) -> list[dict[str, Any]]:
        """Every parameter combination, in a deterministic order."""
        keys = list(self.grid)
        return [dict(zip(keys, vals)) for vals in itertools.product(*(self.grid[k] for k in keys))]

    def max_lookback(self) -> int:
        return max(self.lookback(p) for p in self.grid_points())


# ---------------------------------------------------------------- indicators (causal)
def sma(x: pd.Series, n: int) -> pd.Series:
    return x.rolling(int(n), min_periods=int(n)).mean()


def rsi_wilder(close: pd.Series, n: int) -> pd.Series:
    """RSI with Wilder smoothing, seeded by the simple mean of the first n changes; defined from bar n."""
    n = int(n)
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    out = pd.Series(np.nan, index=close.index)
    if len(close) <= n:
        return out

    def wilder(x: pd.Series) -> pd.Series:
        seeded = x.iloc[n:].copy()
        seeded.iloc[0] = x.iloc[1:n + 1].mean()
        return seeded.ewm(alpha=1.0 / n, adjust=False).mean()

    ag, al = wilder(gain), wilder(loss)
    rs = ag / al
    r = 100.0 - 100.0 / (1.0 + rs)
    r = r.where(al > 0, np.where(ag > 0, 100.0, 50.0))
    out.iloc[n:] = r.to_numpy()
    return out


def _close(bars: pd.DataFrame) -> pd.Series:
    return bars["close"].astype(float)


def _zeros(bars: pd.DataFrame) -> pd.Series:
    return pd.Series(0, index=bars.index, dtype=int)


# ---------------------------------------------------------------- templates
def _trend_sma(bars, p, ctx):
    c = _close(bars)
    fast, slow = sma(c, p["fast"]), sma(c, p["slow"])
    return ((c > slow) & (fast > slow)).astype(int)


def _tsmom(bars, p, ctx):
    c = _close(bars)
    ret = c / c.shift(int(p["lookback"])) - 1.0
    return (ret > 0).astype(int)


def _donchian(bars, p, ctx):
    c = bars["close"].to_numpy(dtype=float)
    hi = bars["high"].astype(float).shift(1).rolling(int(p["entry"]), min_periods=int(p["entry"])).max().to_numpy()
    lo = bars["low"].astype(float).shift(1).rolling(int(p["exit"]), min_periods=int(p["exit"])).min().to_numpy()
    out = np.zeros(c.size, dtype=int)
    on = 0
    for t in range(c.size):
        if on == 0 and c[t] > hi[t]:          # NaN comparisons are False: no entry during warm-up
            on = 1
        elif on == 1 and c[t] < lo[t]:
            on = 0
        out[t] = on
    return pd.Series(out, index=bars.index)


def _bench_close(bars: pd.DataFrame, ctx: dict) -> pd.Series | None:
    bench = ctx.get("bench")
    if bench is None or len(bench) == 0 or "close" not in bench:
        return None
    # Forward-fill only carries past values forward, so alignment stays causal.
    return bench["close"].astype(float).reindex(bars.index).ffill()


def _rel_strength(bars, p, ctx):
    b = _bench_close(bars, ctx)
    if b is None:
        return _zeros(bars)
    c = _close(bars)
    n = int(p["lookback"])
    rel = (c / c.shift(n) - 1.0) - (b / b.shift(n) - 1.0)
    return ((rel > 0) & (c > sma(c, p["trend"]))).astype(int)


def _pullback(bars, p, ctx):
    cs = _close(bars)
    c = cs.to_numpy()
    s200 = sma(cs, 200).to_numpy()
    s5 = sma(cs, 5).to_numpy()
    rsi = rsi_wilder(cs, p["rsi_len"]).to_numpy()
    entry_rsi, max_hold = float(p["entry_rsi"]), int(p["max_hold"])
    out = np.zeros(c.size, dtype=int)
    on, entered = 0, -1
    for t in range(c.size):
        if on:
            if c[t] > s5[t] or t - entered >= max_hold:
                on = 0                         # exit at this close; no same-bar re-entry
        elif c[t] > s200[t] and rsi[t] < entry_rsi:
            on, entered = 1, t
        out[t] = on
    return pd.Series(out, index=bars.index)


def _events(ctx: dict) -> list[EarningsEvent]:
    raw = ctx.get("earnings") or []
    return [e if isinstance(e, EarningsEvent) else EarningsEvent.model_validate(e) for e in raw]


def _pead(bars, p, ctx):
    """A report dated d is known after the close of d. The first decision is at the close of the next trading
    day d1 (first bar dated after d): if surprise_pct >= min_surprise and close[d1] > close[d1 - 1], hold long
    from the close of d1 for `hold` bars."""
    events = _events(ctx)
    out = np.zeros(len(bars), dtype=int)
    if not events or len(bars) < 2:
        return pd.Series(out, index=bars.index)
    c = bars["close"].to_numpy(dtype=float)
    idx = bars.index
    hold, min_s = int(p["hold"]), float(p["min_surprise"])
    for e in events:
        if e.surprise_pct is None or e.surprise_pct < min_s:
            continue
        d1 = int(idx.searchsorted(pd.Timestamp(e.date), side="right"))
        if d1 < 1 or d1 >= len(idx):
            continue
        if c[d1] > c[d1 - 1]:
            out[d1:d1 + hold] = 1
    return pd.Series(out, index=bars.index)


TEMPLATES: dict[str, Template] = {
    t.name: t for t in [
        Template(
            "trend_sma",
            "Long while close > SMA(slow) and SMA(fast) > SMA(slow).",
            "Faber 2007, 'A Quantitative Approach to Tactical Asset Allocation'",
            {"fast": [20, 50], "slow": [100, 200]},
            lambda p: int(p["slow"]),
            _trend_sma,
        ),
        Template(
            "tsmom",
            "Long while the trailing lookback-day return is positive.",
            "Moskowitz, Ooi & Pedersen 2012, 'Time series momentum'",
            {"lookback": [63, 126, 252]},
            lambda p: int(p["lookback"]),
            _tsmom,
        ),
        Template(
            "donchian_breakout",
            "Enter on a close above the highest high of the prior `entry` bars; exit on a close below the lowest "
            "low of the prior `exit` bars.",
            "Classic trend following (Donchian channel breakout)",
            {"entry": [20, 55], "exit": [10, 20]},
            lambda p: max(int(p["entry"]), int(p["exit"])),
            _donchian,
        ),
        Template(
            "rel_strength",
            "Long while the lookback-day return minus the benchmark's is positive and close > SMA(trend).",
            "Jegadeesh & Titman 1993, momentum (relative version)",
            {"lookback": [63, 126], "trend": [50, 200]},
            lambda p: max(int(p["lookback"]), int(p["trend"])),
            _rel_strength,
        ),
        Template(
            "pullback_in_trend",
            "Enter when close > SMA200 and RSI(rsi_len) < entry_rsi; exit when close > SMA5 or after max_hold "
            "bars.",
            "Short-term reversal inside a long-term trend",
            {"rsi_len": [2, 3], "entry_rsi": [10, 25], "max_hold": [5, 10]},
            lambda p: 200,
            _pullback,
        ),
        Template(
            "pead",
            "After an earnings report with surprise_pct >= min_surprise and a positive next-day return, long for "
            "`hold` bars. Zero signal without earnings data.",
            "Bernard & Thomas 1989, post-earnings-announcement drift",
            {"min_surprise": [2, 5], "hold": [20, 40]},
            lambda p: int(p["hold"]) + 2,
            _pead,
        ),
    ]
}


def total_trials() -> int:
    """Total number of parameter sets across all templates."""
    return sum(len(t.grid_points()) for t in TEMPLATES.values())
