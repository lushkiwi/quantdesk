from datetime import date

import numpy as np
import pandas as pd
import pytest

from quantdesk.data.earnings import FETCH_LIMIT, HISTORY, earnings, parse_earnings_dates

TODAY = date(2026, 11, 27)

# Recorded from yfinance 1.8 Ticker("AAPL").get_earnings_dates(limit=16) on 2026-11-27 (first 6 rows).
RECORDED = [
    ("2027-01-28 16:00", 2.91, np.nan, np.nan),
    ("2026-11-02 16:00", 1.98, 2.10, 5.80),
    ("2026-07-30 16:00", 1.89, 2.02, 6.74),
    ("2026-04-30 16:00", 1.94, 2.01, 3.46),
    ("2026-01-29 16:00", 2.67, 2.84, 6.25),
    ("2025-10-30 16:00", 1.77, 1.85, 4.52),
]


def _frame(rows=RECORDED):
    idx = pd.DatetimeIndex([pd.Timestamp(t) for t, *_ in rows], name="Earnings Date").tz_localize("America/New_York")
    return pd.DataFrame([r[1:] for r in rows], index=idx, columns=["EPS Estimate", "Reported EPS", "Surprise(%)"])


class FakeTicker:
    def __init__(self, result=None, exc=None):
        self.result, self.exc = result, exc
        self.calls = []

    def get_earnings_dates(self, limit=12):
        self.calls.append(limit)
        if self.exc:
            raise self.exc
        return self.result


def test_parses_recorded_frame():
    nxt, hist = parse_earnings_dates(_frame(), TODAY)
    assert nxt == date(2027, 1, 28)
    assert [e.date for e in hist] == [date(2025, 10, 30), date(2026, 1, 29), date(2026, 4, 30), date(2026, 7, 30),
                                      date(2026, 11, 2)]
    last = hist[-1]
    assert (last.eps_estimate, last.eps_actual, last.surprise_pct) == (1.98, 2.10, 5.80)


def test_keeps_last_history_and_computes_missing_surprise():
    rows = [(f"{2010 + i // 4}-{1 + 3 * (i % 4):02d}-15 08:30", 1.0, 1.1, np.nan) for i in range(HISTORY + 4)]
    nxt, hist = parse_earnings_dates(_frame(rows), TODAY)
    assert nxt is None and len(hist) == HISTORY
    assert hist[-1].date == date(2021, 10, 15)
    assert hist[0].surprise_pct == pytest.approx(10.0)


def test_report_today_counts_as_next_until_reported():
    rows = [("2026-11-27 16:00", 1.0, np.nan, np.nan), ("2026-08-01 16:00", 1.0, 0.9, -10.0)]
    nxt, hist = parse_earnings_dates(_frame(rows), TODAY)
    assert nxt == TODAY and [e.date for e in hist] == [date(2026, 8, 1)]


def test_earnings_uses_ticker_factory():
    t = FakeTicker(_frame())
    nxt, hist = earnings("AAPL", today=TODAY, ticker_factory=lambda s: t)
    assert nxt == date(2027, 1, 28) and len(hist) == 5 and t.calls == [FETCH_LIMIT]


@pytest.mark.parametrize("ticker", [
    FakeTicker(None),                                      # ETFs often return None
    FakeTicker(pd.DataFrame()),
    FakeTicker(exc=KeyError("Earnings Date")),
    FakeTicker(exc=RuntimeError("HTTP 404")),
    FakeTicker(pd.DataFrame({"foo": [1]}, index=["not a date"])),
])
def test_never_raises(ticker):
    assert earnings("SPY", today=TODAY, ticker_factory=lambda s: ticker) == (None, [])


def test_factory_failure_never_raises():
    def bad(symbol):
        raise ImportError("no yfinance")
    assert earnings("AAPL", ticker_factory=bad) == (None, [])


@pytest.mark.live
def test_live_earnings_aapl():
    nxt, hist = earnings("AAPL")
    print(f"AAPL next earnings {nxt}; history {len(hist)} reports, last {hist[-1] if hist else None}")
    assert len(hist) >= 8
    assert hist == sorted(hist, key=lambda e: e.date)
    assert all(e.eps_actual is not None for e in hist[-4:])
    assert nxt is None or nxt >= date.today()
