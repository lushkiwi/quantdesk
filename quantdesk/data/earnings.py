"""Earnings dates and EPS surprises from Yahoo Finance (yfinance). Never raises.

yfinance 1.8 `Ticker.get_earnings_dates(limit)` returns a DataFrame indexed by "Earnings Date" (tz-aware,
America/New_York, the announcement time: 16:00 = after the close, ~08:30 = before the open) with columns
"EPS Estimate", "Reported EPS", "Surprise(%)". Future rows have NaN for Reported EPS and Surprise(%).
The time of day is dropped here (EarningsEvent holds a date only).
"""
from __future__ import annotations

import logging
import math
from datetime import date, datetime
from typing import Any, Callable
from zoneinfo import ZoneInfo

import pandas as pd

from quantdesk.types import EarningsEvent

log = logging.getLogger(__name__)
NY = ZoneInfo("America/New_York")
HISTORY = 44         # ~11 years: enough for the PEAD template to walk forward
FETCH_LIMIT = 48


def _default_ticker(symbol: str) -> Any:
    import yfinance as yf          # heavy import; only when earnings are actually requested

    return yf.Ticker(symbol)


def _col(df: pd.DataFrame, *needles: str) -> str | None:
    for c in df.columns:
        name = str(c).lower()
        if any(n in name for n in needles):
            return c
    return None


def _num(v: Any) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def parse_earnings_dates(df: pd.DataFrame | None, today: date) -> tuple[date | None, list[EarningsEvent]]:
    """(next report date >= today, up to the last HISTORY reports before today, oldest first)."""
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return None, []
    est_c = _col(df, "estimate")
    act_c = _col(df, "reported", "actual")
    sur_c = _col(df, "surprise")
    idx = pd.DatetimeIndex(pd.to_datetime(df.index))
    if idx.tz is not None:
        idx = idx.tz_convert(NY)
    dates = [ts.date() for ts in idx]
    future: list[date] = []
    past: dict[date, EarningsEvent] = {}
    for d, (_, row) in zip(dates, df.iterrows()):
        est = _num(row[est_c]) if est_c else None
        act = _num(row[act_c]) if act_c else None
        sur = _num(row[sur_c]) if sur_c else None
        if act is None and d >= today:
            future.append(d)
            continue
        if d > today:
            continue
        if sur is None and act is not None and est not in (None, 0.0):
            sur = (act - est) / abs(est) * 100.0
        past[d] = EarningsEvent(date=d, eps_estimate=est, eps_actual=act, surprise_pct=sur)
    history = [past[d] for d in sorted(past)][-HISTORY:]
    return (min(future) if future else None), history


def earnings(symbol: str, *, today: date | None = None,
             ticker_factory: Callable[[str], Any] = _default_ticker) -> tuple[date | None, list[EarningsEvent]]:
    """Next earnings date and the last ~44 reports with surprise %. `(None, [])` on any failure or for ETFs."""
    today = today or datetime.now(NY).date()
    try:
        df = ticker_factory(symbol).get_earnings_dates(limit=FETCH_LIMIT)
        return parse_earnings_dates(df, today)
    except Exception as e:                 # yfinance raises many types (HTTP, parsing, KeyError for ETFs)
        log.info("earnings for %s unavailable: %s: %s", symbol, type(e).__name__, e)
        return None, []
