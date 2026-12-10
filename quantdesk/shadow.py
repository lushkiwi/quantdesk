"""Shadow book: what an OrderPlan would have done, simulated on the daily bars after the decision.

Rules (conservative where daily bars cannot tell the order of events):
- Entry: buy limit fills on the first bar dated <= entry_expires whose low <= entry, at min(open, entry).
  No fill by then -> "unfilled".
- After the fill the stop is checked first on every bar, including the fill bar (any low below the entry is reached
  after the price crossed the entry). A bar that touches both the stop and a target is a stop. A bar that opens
  below the stop exits at the open (gap), else at the stop.
- Targets count on the fill bar only if the fill was at the open (an intrabar high may have come before the fill).
  Target exits are at the target price (a gap above the target is not credited).
- Half the position exits at T1, the other half at T2, the stop or the time stop (the stop does not move).
  A 1-share plan is a single bracket to T2, as at the broker.
- Time stop: whatever is still open exits at the close of the first bar dated >= time_stop.
- R per leg = (exit * (1 - c) - fill * (1 + c)) / (fill - stop), c = (fee_bps + slippage_bps) / 1e4 per side, so R is
  relative to the actual fill. r_multiple = 0.5 * R(T1 leg) + 0.5 * R(T2 leg).
- Status: "win" if T1 traded before the stop (the event p_win predicts), "loss" if the stop came first,
  "time_stop" if neither did before the time stop, "open" while any part is unresolved.

Win / loss resolution idea after gemini_tradingagents/score.py (github.com/51bodila/Gemini-TradingAgents, MIT).
"""
from __future__ import annotations

from datetime import date
from typing import Literal, Optional

import pandas as pd
from pydantic import BaseModel, Field

from quantdesk.config import Costs
from quantdesk.types import Decision, OrderPlan

Status = Literal["open", "unfilled", "win", "loss", "time_stop"]


class LegExit(BaseModel):
    weight: float
    target: float
    exit_date: Optional[date] = None
    exit_price: Optional[float] = None
    reason: Optional[Literal["target", "stop", "time_stop"]] = None
    r: Optional[float] = None                 # net of costs


class Outcome(BaseModel):
    """Shared type (defined here): result of simulate_plan."""
    status: Status
    entry_date: Optional[date] = None
    fill_price: Optional[float] = None
    exit_date: Optional[date] = None          # date the last open leg exited
    exit_price: Optional[float] = None        # weighted average exit
    t1_hit: bool = False                      # Target 1 traded before the stop
    r_multiple: Optional[float] = None        # net of costs; None until resolved
    gross_r: Optional[float] = None           # before costs
    legs: list[LegExit] = Field(default_factory=list)

    @property
    def resolved(self) -> bool:
        return self.status in ("win", "loss", "time_stop")


def _cost(costs: Optional[Costs]) -> float:
    c = costs or Costs()
    return (c.fee_bps + c.slippage_bps) / 1e4


def simulate_plan(plan: OrderPlan, bars_after: pd.DataFrame, costs: Optional[Costs] = None) -> Outcome:
    """Simulate `plan` on `bars_after` (bars strictly after the decision date, ascending)."""
    c = _cost(costs)
    legs = ([LegExit(weight=1.0, target=plan.target_2)] if plan.qty < 2 else
            [LegExit(weight=0.5, target=plan.target_1), LegExit(weight=0.5, target=plan.target_2)])
    fill: Optional[float] = None
    fill_date: Optional[date] = None
    t1_hit = stopped = False

    for ts, o, h, l, cl in zip(bars_after.index, bars_after["open"], bars_after["high"], bars_after["low"],
                               bars_after["close"]):
        d = ts.date() if hasattr(ts, "date") else ts
        targets_ok = True
        if fill is None:
            if d > plan.entry_expires:
                return Outcome(status="unfilled", legs=legs)
            if l > plan.entry:
                continue
            fill, fill_date = min(o, plan.entry), d
            targets_ok = o <= plan.entry
        live = [g for g in legs if g.exit_date is None]
        if l <= plan.stop:
            px = min(o, plan.stop)
            for g in live:
                g.exit_date, g.exit_price, g.reason = d, px, "stop"
            stopped = True
            break
        if targets_ok:
            if h >= plan.target_1:
                t1_hit = True
            for g in live:
                if h >= g.target:
                    g.exit_date, g.exit_price, g.reason = d, g.target, "target"
        if d >= plan.time_stop:
            for g in legs:
                if g.exit_date is None:
                    g.exit_date, g.exit_price, g.reason = d, cl, "time_stop"
        if all(g.exit_date is not None for g in legs):
            break

    if fill is None:
        return Outcome(status="open", legs=legs)
    risk = fill - plan.stop if fill > plan.stop else plan.entry - plan.stop
    gross = 0.0
    for g in legs:
        if g.exit_price is not None:
            g.r = (g.exit_price * (1 - c) - fill * (1 + c)) / risk
            gross += g.weight * (g.exit_price - fill) / risk
    out = Outcome(status="open", entry_date=fill_date, fill_price=fill, t1_hit=t1_hit, legs=legs)
    if any(g.exit_date is None for g in legs):
        return out
    out.status = "win" if t1_hit else "loss" if stopped else "time_stop"
    out.exit_date = max(g.exit_date for g in legs)
    out.exit_price = sum(g.weight * g.exit_price for g in legs)
    out.r_multiple = sum(g.weight * g.r for g in legs)
    out.gross_r = gross
    return out


def simulate_decision(decision: Decision, bars: pd.DataFrame, costs: Optional[Costs] = None) -> Optional[Outcome]:
    """Outcome of a decision's plan using only bars dated after decision.as_of; None if it has no plan."""
    if decision.plan is None:
        return None
    after = bars[bars.index > pd.Timestamp(decision.as_of)] if len(bars) else bars
    return simulate_plan(decision.plan, after, costs)
