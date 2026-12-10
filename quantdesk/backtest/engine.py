"""Daily close-to-close backtest engine (long-only, positions 0/1).

Timing: the position decided at the close of bar t earns the return from close t to close t+1, so the strategy
return on day t is position[t-1] * (close[t] / close[t-1] - 1). A change of position at the close of t costs
(fee_bps + slippage_bps) / 1e4 * |position[t] - position[t-1]|, charged on day t. The series starts flat
(position[-1] = 0), so the first bar never earns a market return.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from quantdesk.backtest.stats import PERIODS_PER_YEAR, sharpe
from quantdesk.config import Costs
from quantdesk.types import Metrics

PROFIT_FACTOR_CAP = 999.0   # reported when there are winning trades and no losing ones (keeps JSON finite)


@dataclass(frozen=True)
class Trade:
    """A completed round trip. `ret` compounds the daily strategy returns from the entry day through the exit day,
    so it includes the entry and exit costs. `bars_held` = number of close-to-close returns earned."""
    entry_date: date
    exit_date: date
    ret: float
    bars_held: int


def cost_rate(costs: Costs) -> float:
    """Per-side cost as a fraction of notional."""
    return (costs.fee_bps + costs.slippage_bps) / 1e4


def close_returns(close: np.ndarray) -> np.ndarray:
    """Close-to-close returns with 0 on the first bar."""
    c = np.asarray(close, dtype=float)
    r = np.zeros(c.size)
    if c.size > 1:
        r[1:] = c[1:] / c[:-1] - 1.0
    return r


def strategy_returns(close_ret: np.ndarray, pos: np.ndarray, cost: float) -> np.ndarray:
    """Core accounting on arrays: prev * r - cost * |pos - prev|, starting flat."""
    p = np.asarray(pos, dtype=float)
    prev = np.empty_like(p)
    if p.size:
        prev[0] = 0.0
        prev[1:] = p[:-1]
    return prev * close_ret - cost * np.abs(p - prev)


def _as_position(bars: pd.DataFrame, position: pd.Series | np.ndarray) -> np.ndarray:
    if isinstance(position, pd.Series):
        position = position.reindex(bars.index)
    p = np.asarray(position, dtype=float)
    if p.shape[0] != len(bars):
        raise ValueError("position length does not match bars")
    return np.nan_to_num(p, nan=0.0)


def extract_trades(index: pd.Index, pos: np.ndarray, rets: np.ndarray) -> list[Trade]:
    """Completed trades from a position array and the matching strategy returns. An open position at the end is
    not a completed trade."""
    trades: list[Trade] = []
    entry = None
    prev = 0.0
    for t in range(pos.size):
        cur = pos[t]
        if prev == 0.0 and cur != 0.0:
            entry = t
        elif prev != 0.0 and cur == 0.0 and entry is not None:
            r = float(np.prod(1.0 + rets[entry:t + 1]) - 1.0)
            trades.append(Trade(_to_date(index[entry]), _to_date(index[t]), r, t - entry))
            entry = None
        prev = cur
    return trades


def _to_date(x) -> date:
    return x.date() if hasattr(x, "date") else x


def simulate(bars: pd.DataFrame, position: pd.Series | np.ndarray, costs: Costs) -> tuple[pd.Series, list[Trade]]:
    """Daily strategy returns (indexed like bars) and completed trades for a 0/1 position decided at each close."""
    pos = _as_position(bars, position)
    r = close_returns(bars["close"].to_numpy(dtype=float))
    rets = strategy_returns(r, pos, cost_rate(costs))
    return pd.Series(rets, index=bars.index, name="ret"), extract_trades(bars.index, pos, rets)


def max_drawdown(returns) -> float:
    """Worst peak-to-trough of the compounded equity curve (starting equity 1 counts as a peak); <= 0."""
    a = np.asarray(returns, dtype=float)
    if a.size == 0:
        return 0.0
    eq = np.concatenate([[1.0], np.cumprod(1.0 + a)])
    peak = np.maximum.accumulate(eq)
    return float(min(0.0, np.min(eq / peak - 1.0)))


def metrics(returns: pd.Series | np.ndarray, trades: list[Trade],
            position: pd.Series | np.ndarray | None = None) -> Metrics:
    """Summary metrics. CAGR uses 252 days/year; Sharpe is annualized by sqrt(252), rf = 0.

    exposure = fraction of days that earned a market return (position held from the prior close). Pass the
    `position` that produced the returns to count an open position too; without it exposure is estimated from the
    completed trades only. profit_factor = gross gains / gross losses over completed trades (0 with no trades,
    PROFIT_FACTOR_CAP with gains and no losses).
    """
    a = np.nan_to_num(np.asarray(returns, dtype=float), nan=0.0)
    days = int(a.size)
    if days == 0:
        return Metrics()
    growth = float(np.prod(1.0 + a))
    total = growth - 1.0
    cagr = growth ** (PERIODS_PER_YEAR / days) - 1.0 if growth > 0 else -1.0
    rets = [t.ret for t in trades]
    gains = sum(r for r in rets if r > 0)
    losses = -sum(r for r in rets if r < 0)
    if not rets:
        pf = 0.0
    elif losses > 0:
        pf = gains / losses
    else:
        pf = PROFIT_FACTOR_CAP if gains > 0 else 0.0
    if position is not None:
        p = np.nan_to_num(np.asarray(position, dtype=float), nan=0.0)
        held = np.concatenate([[0.0], p[:-1]]) != 0.0
        exposure = float(held.mean())
    else:
        exposure = min(1.0, sum(t.bars_held for t in trades) / days)
    return Metrics(
        total_return=total,
        cagr=cagr if math.isfinite(cagr) else 0.0,
        sharpe=sharpe(a),
        max_drawdown=max_drawdown(a),
        trades=len(trades),
        win_rate=sum(1 for r in rets if r > 0) / len(rets) if rets else 0.0,
        profit_factor=float(min(pf, PROFIT_FACTOR_CAP)),
        exposure=exposure,
        avg_hold_days=float(np.mean([t.bars_held for t in trades])) if trades else 0.0,
        days=days,
    )
