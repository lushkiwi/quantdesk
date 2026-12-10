"""Indicators and the per-symbol metric snapshot. Pure functions, no I/O.

Every value for bar t uses rows <= t only. RSI and ATR use Wilder smoothing: the first average is the simple mean
of the first n values, then avg_t = (avg_{t-1} * (n - 1) + x_t) / n.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

TRADING_DAYS = 252
METRIC_KEYS = ("last_close ret_1d ret_5d ret_20d ret_60d ret_250d sma20 sma50 sma200 rsi14 atr14 atr14_pct "
               "vol20_ann vol250_ann max_dd_250 high_52w low_52w adv20_usd").split()
BENCH_KEYS = ("rel_ret_60d", "beta_250")


def sma(s: pd.Series, n: int) -> pd.Series:
    """Simple moving average; NaN until n values are available."""
    return s.rolling(n, min_periods=n).mean()


def ema(s: pd.Series, n: int) -> pd.Series:
    """Exponential moving average with span n (alpha = 2 / (n + 1)), seeded at the first value; NaN for the
    first n - 1 bars so early values are not mistaken for a converged average."""
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def _wilder(x: np.ndarray, n: int) -> np.ndarray:
    """Wilder's running average over x (NaNs before the first valid value are skipped)."""
    out = np.full(len(x), np.nan)
    valid = np.flatnonzero(~np.isnan(x))
    if len(valid) < n:
        return out
    first = valid[0]
    seed_end = first + n - 1
    if np.isnan(x[first:seed_end + 1]).any():
        return out
    avg = x[first:seed_end + 1].mean()
    out[seed_end] = avg
    for i in range(seed_end + 1, len(x)):
        avg = (avg * (n - 1) + x[i]) / n
        out[i] = avg
    return out


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    """Wilder RSI. First value at index n (needs n price changes). All-gain windows give 100, flat windows 50."""
    d = close.diff().to_numpy(dtype=float)
    gain = _wilder(np.where(np.isnan(d), np.nan, np.maximum(d, 0.0)), n)
    loss = _wilder(np.where(np.isnan(d), np.nan, np.maximum(-d, 0.0)), n)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = 100.0 - 100.0 / (1.0 + gain / loss)
    r = np.where((loss == 0) & (gain > 0), 100.0, r)
    r = np.where((loss == 0) & (gain == 0), 50.0, r)
    return pd.Series(r, index=close.index, name=f"rsi{n}")


def true_range(bars: pd.DataFrame) -> pd.Series:
    """max(high - low, |high - prev close|, |low - prev close|); the first bar has no prev close, so high - low."""
    prev = bars["close"].shift(1)
    tr = pd.concat([bars["high"] - bars["low"], (bars["high"] - prev).abs(), (bars["low"] - prev).abs()], axis=1)
    return tr.max(axis=1, skipna=True)


def atr(bars: pd.DataFrame, n: int = 14) -> pd.Series:
    """Wilder ATR. First value at index n - 1 (mean of the first n true ranges)."""
    return pd.Series(_wilder(true_range(bars).to_numpy(dtype=float), n), index=bars.index, name=f"atr{n}")


def max_drawdown(close: pd.Series) -> float:
    """Worst peak-to-trough decline as a negative fraction (0.0 if it never fell)."""
    return float((close / close.cummax() - 1.0).min())


def _ret(close: pd.Series, k: int) -> float | None:
    return float(close.iloc[-1] / close.iloc[-1 - k] - 1.0) if len(close) > k else None


def compute_metrics(bars: pd.DataFrame, bench: pd.DataFrame | None = None) -> dict[str, float]:
    """Snapshot metrics as of the last row of `bars`.

    Returns and volatilities are fractions; atr14_pct is a percent of the last close (types.py convention: the
    `_pct` suffix means percent). Keys that need more history than is available are omitted, never NaN.
    Benchmark keys (rel_ret_60d, beta_250) are computed on the dates both series share, and only when the
    benchmark has a bar on this symbol's last date; benchmark rows after that date are ignored.
    """
    m: dict[str, float | None] = {}
    if bars is None or bars.empty:
        return {}
    c = bars["close"].astype(float)
    n = len(c)
    rets = c.pct_change().dropna()
    m["last_close"] = float(c.iloc[-1])
    for k in (1, 5, 20, 60, 250):
        m[f"ret_{k}d"] = _ret(c, k)
    for k in (20, 50, 200):
        m[f"sma{k}"] = float(c.iloc[-k:].mean()) if n >= k else None
    m["rsi14"] = float(rsi(c, 14).iloc[-1]) if n > 14 else None
    a = float(atr(bars, 14).iloc[-1]) if n >= 14 else None
    m["atr14"] = a
    m["atr14_pct"] = 100.0 * a / m["last_close"] if a is not None and m["last_close"] else None
    m["vol20_ann"] = float(rets.iloc[-20:].std(ddof=1) * math.sqrt(TRADING_DAYS)) if len(rets) >= 20 else None
    m["vol250_ann"] = float(rets.iloc[-250:].std(ddof=1) * math.sqrt(TRADING_DAYS)) if len(rets) >= 250 else None
    m["max_dd_250"] = max_drawdown(c.iloc[-250:]) if n >= 250 else None
    m["high_52w"] = float(bars["high"].iloc[-TRADING_DAYS:].max()) if n >= TRADING_DAYS else None
    m["low_52w"] = float(bars["low"].iloc[-TRADING_DAYS:].min()) if n >= TRADING_DAYS else None
    m["adv20_usd"] = float((c * bars["volume"]).iloc[-20:].mean()) if n >= 20 else None

    if bench is not None and not bench.empty:
        b = bench["close"].astype(float)
        b = b[b.index <= c.index[-1]]
        if len(b) and b.index[-1] == c.index[-1]:
            joined = pd.concat([c.rename("s"), b.rename("b")], axis=1, join="inner").dropna()
            rs, rb = _ret(joined["s"], 60), _ret(joined["b"], 60)
            m["rel_ret_60d"] = rs - rb if rs is not None and rb is not None else None
            jr = joined.pct_change().dropna().iloc[-250:]
            if len(jr) >= 250 and jr["b"].var(ddof=1) > 0:
                m["beta_250"] = float(jr["s"].cov(jr["b"]) / jr["b"].var(ddof=1))
    return {k: float(v) for k, v in m.items() if v is not None and math.isfinite(v)}
