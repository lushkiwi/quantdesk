"""Empirical base rates for the judge: how often did Target 1 trade before the stop after this template's past entries?

For every bar where the template's position turned on (with the current parameters), buy at that close, put the stop
`stop_atr` ATR(14) below and Target 1 `t1_r` R above, then walk forward `horizon` bars on daily highs and lows.
Stop first (or both in one bar) = loss, Target 1 first = win, neither = timeout (marked to the close).
The current parameters were picked on the latest training window, so older entries are partly in-sample: these rates
anchor the judge's probability, they are not a forecast.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel

from quantdesk.data.metrics import atr

STOP_GRID = (1.5, 2.0, 2.5)
T1_GRID = (1.0, 1.5, 2.0)


class BaseRate(BaseModel):
    stop_atr: float
    t1_r: float
    entries: int
    win_rate: float            # Target 1 before the stop
    loss_rate: float           # stop first
    mean_r: float              # wins = t1_r, losses = -1, timeouts marked to the close, before costs


def entry_bars(position: pd.Series) -> np.ndarray:
    pos = position.to_numpy()
    prev = np.concatenate([[0], pos[:-1]])
    return np.flatnonzero((pos == 1) & (prev == 0))


def base_rates(bars: pd.DataFrame, position: pd.Series, horizon: int = 20,
               stops=STOP_GRID, targets=T1_GRID) -> list[BaseRate]:
    high, low, close = (bars[c].to_numpy(float) for c in ("high", "low", "close"))
    a = atr(bars, 14).to_numpy(float)
    entries = [i for i in entry_bars(position) if np.isfinite(a[i]) and i + 1 < len(bars)]
    out = []
    for k in stops:
        for r in targets:
            wins = losses = 0
            rs: list[float] = []
            for i in entries:
                entry = close[i]
                risk = k * a[i]
                stop, t1 = entry - risk, entry + r * risk
                end = min(i + horizon, len(bars) - 1)
                result = None
                for j in range(i + 1, end + 1):
                    if low[j] <= stop:
                        result = -1.0
                        losses += 1
                        break
                    if high[j] >= t1:
                        result = r
                        wins += 1
                        break
                rs.append(result if result is not None else (close[end] - entry) / risk)
            n = len(entries)
            out.append(BaseRate(stop_atr=k, t1_r=r, entries=n, win_rate=wins / n if n else 0.0,
                                loss_rate=losses / n if n else 0.0, mean_r=float(np.mean(rs)) if rs else 0.0))
    return out


def render(rates: list[BaseRate], template: str, horizon: int) -> str:
    if not rates or rates[0].entries == 0:
        return f"Base rates for {template}: no past entries."
    lines = [f"Base rates after past `{template}` entries ({rates[0].entries} entries, {horizon}-bar window, "
             "before costs; partly in-sample):", "",
             "| stop (ATR) | Target 1 (R) | T1 before stop | stop first | mean R |", "|---|---|---|---|---|"]
    for b in rates:
        lines.append(f"| {b.stop_atr:g} | {b.t1_r:g} | {b.win_rate:.0%} | {b.loss_rate:.0%} | {b.mean_r:+.2f} |")
    return "\n".join(lines)
