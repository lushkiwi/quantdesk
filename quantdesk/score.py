"""Scorecard: shadow-book outcomes of AI and baseline decisions, calibration of AI p_win, and SPY over the same span.

Both sources are scored on the shadow book (simulated from daily bars, see shadow.py), never on broker fills, so the
comparison is like for like. A call counts once it has a GO / GO SMALLER verdict and a plan. The Brier score is the
mean of (p_win - outcome)^2 over resolved AI calls, outcome 1 when Target 1 traded before the stop: 0 is perfect,
0.25 is a coin flip said with p = 0.5. `bars_fn(symbol, start) -> bars DataFrame` is injected; nothing here touches
the network.

Report layout after gemini_tradingagents/score.py (github.com/51bodila/Gemini-TradingAgents, MIT).
"""
from __future__ import annotations

from datetime import date, datetime, time
from typing import Callable, Optional
from zoneinfo import ZoneInfo

import pandas as pd

from quantdesk.config import Costs
from quantdesk.shadow import Outcome, simulate_decision
from quantdesk.types import Decision, HistoryState

BarsFn = Callable[[str, date], pd.DataFrame]
MIN_CALIBRATION_CALLS = 20
BUCKETS = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0)]
NY = ZoneInfo("America/New_York")


def _bars(bars_fn: BarsFn, symbol: str, start: date) -> pd.DataFrame:
    try:
        b = bars_fn(symbol, start)
    except Exception:
        b = None
    if b is None or len(b) == 0:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"], index=pd.DatetimeIndex([]))
    return b


def outcomes(journal, bars_fn: BarsFn, costs: Optional[Costs] = None,
             source: Optional[str] = None) -> list[tuple[Decision, Outcome]]:
    """(decision, outcome) for every GO / GO SMALLER decision with a plan, bars fetched once per symbol."""
    calls = [d for d in journal.decisions(source=source) if d.final in ("GO", "GO SMALLER") and d.plan is not None]
    starts: dict[str, date] = {}
    for d in calls:
        starts[d.symbol] = min(starts.get(d.symbol, d.as_of), d.as_of)
    cache = {s: _bars(bars_fn, s, start) for s, start in starts.items()}
    return [(d, simulate_decision(d, cache[d.symbol], costs)) for d in calls]


def _row(name: str, rows: list[tuple[Decision, Outcome]]) -> str:
    filled = sum(o.entry_date is not None for _, o in rows)
    res = [o for _, o in rows if o.resolved]
    if res:
        wr = f"{sum(o.status == 'win' for o in res) / len(res):.0%}"
        total = sum(o.r_multiple for o in res)
        mean, tot = f"{total / len(res):+.2f}", f"{total:+.2f}"
    else:
        wr = mean = tot = "-"
    return f"| {name} | {len(rows)} | {filled} | {len(res)} | {wr} | {mean} | {tot} |"


def _scored_ai(rows: list[tuple[Decision, Outcome]]) -> list[tuple[float, float]]:
    """(p_win, outcome 0/1) for resolved AI calls that carry a p_win."""
    return [(d.p_win, 1.0 if o.status == "win" else 0.0) for d, o in rows
            if d.source == "ai" and o.resolved and d.p_win is not None]


def brier(scored: list[tuple[float, float]]) -> Optional[float]:
    return sum((p - y) ** 2 for p, y in scored) / len(scored) if scored else None


def calibration_table(scored: list[tuple[float, float]]) -> str:
    lines = ["| predicted p_win | calls | mean p | hit rate |", "|---|---:|---:|---:|"]
    for i, (lo, hi) in enumerate(BUCKETS):
        last = i == len(BUCKETS) - 1
        g = [(p, y) for p, y in scored if lo <= p < hi or (last and p == hi)]
        mp = f"{sum(p for p, _ in g) / len(g):.2f}" if g else "-"
        hr = f"{sum(y for _, y in g) / len(g):.0%}" if g else "-"
        lines.append(f"| {lo:.1f} - {hi:.1f} | {len(g)} | {mp} | {hr} |")
    return "\n".join(lines)


def benchmark_return(bars_fn: BarsFn, symbol: str, start: date) -> Optional[tuple[float, date, date]]:
    """Buy and hold from the close of the first bar on/after `start` to the last close: (return, from, to)."""
    b = _bars(bars_fn, symbol, start)
    b = b[b.index >= pd.Timestamp(start)]
    if len(b) < 1:
        return None
    return float(b["close"].iloc[-1] / b["close"].iloc[0] - 1), b.index[0].date(), b.index[-1].date()


def report(journal, bars_fn: BarsFn, costs: Optional[Costs] = None, benchmark: str = "SPY") -> str:
    rows = outcomes(journal, bars_fn, costs)
    if not rows:
        return "# Scorecard\n\nNo GO / GO SMALLER decisions with a plan in the journal yet."
    out = ["# Scorecard", "",
           "Shadow book: simulated from daily bars, conservative (stop wins a same-bar tie), net of fees and "
           "slippage. Win = Target 1 before the stop. R = (exit - fill) / (fill - stop), half at T1, half at T2.", "",
           "| source | decisions | filled | resolved | win rate | mean R | total R |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for src in ("ai", "baseline"):
        out.append(_row(src, [(d, o) for d, o in rows if d.source == src]))
    scored = _scored_ai(rows)
    out += ["", "## AI calibration (p_win = probability Target 1 trades before the stop)", ""]
    if scored:
        mean_p = sum(p for p, _ in scored) / len(scored)
        hit = sum(y for _, y in scored) / len(scored)
        out.append(f"Resolved AI calls with p_win: {len(scored)} · mean p {mean_p:.2f} · hit rate {hit:.0%} · "
                   f"Brier score {brier(scored):.3f} (0 = perfect, 0.25 = coin flip at p = 0.5)")
        out += ["", calibration_table(scored)]
    else:
        out.append("No resolved AI calls yet.")
    first = min(d.as_of for d, _ in rows)
    bench = benchmark_return(bars_fn, benchmark, first)
    out += ["", f"## {benchmark} buy and hold", ""]
    if bench:
        r, d0, d1 = bench
        out.append(f"{benchmark} from the close of {d0} to the close of {d1}: {r:+.2%}")
    else:
        out.append(f"No {benchmark} bars since {first}.")
    return "\n".join(out) + "\n"


def history_state(journal, bars_fn: BarsFn, costs: Optional[Costs] = None) -> HistoryState:
    """Loss streak, last loss time and calibration scale from resolved AI calls (for the risk rules).
    A loss is status "loss" (stop before T1); a time stop ends a streak. last_loss_time is the close (16:00 New York,
    tz-aware) of the newest loss's exit date. The scale is min(1, hit rate / mean p) once >= 20 resolved calls carry
    a p_win, else 1."""
    rows = [(d, o) for d, o in outcomes(journal, bars_fn, costs, source="ai") if o.resolved]
    rows.sort(key=lambda x: (x[1].exit_date, x[0].as_of), reverse=True)
    streak = 0
    for _, o in rows:
        if o.status != "loss":
            break
        streak += 1
    losses = [o.exit_date for _, o in rows if o.status == "loss"]
    last_loss = datetime.combine(losses[0], time(16, 0), tzinfo=NY) if losses else None
    scale = 1.0
    scored = _scored_ai(rows)
    if len(scored) >= MIN_CALIBRATION_CALLS:
        mean_p = sum(p for p, _ in scored) / len(scored)
        hit = sum(y for _, y in scored) / len(scored)
        scale = min(1.0, hit / mean_p) if mean_p > 0 else 1.0
    return HistoryState(consecutive_losses=streak, last_loss_time=last_loss, resolved_calls=len(rows),
                        calibration_scale=scale)
