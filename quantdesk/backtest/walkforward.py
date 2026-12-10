"""Rolling walk-forward validation with an embargo.

Signals are causal (bar t uses rows <= t), so each grid point's signal is computed once on the full series and
sliced. Layout, as bar indices with exclusive ends:

    start = embargo (every grid point is warmed up before the first train bar)
    fold k: train [start + k*test, start + k*test + train)
            gap   embargo bars
            test  [train_end + embargo, train_end + embargo + test)   (the last fold may be shorter)

In each fold the grid point with the best train Sharpe (the train window simulated on its own, starting flat;
ties go to the earlier grid point) is applied to the test window. Test windows are contiguous, so the stitched OOS
position is one continuous path that starts flat on the first OOS bar; a parameter change at a fold boundary is a
real trade and pays costs. Buy-and-hold enters once at the close of the first OOS bar under the same cost model.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quantdesk.backtest.engine import Trade, close_returns, cost_rate, metrics, simulate, strategy_returns
from quantdesk.backtest.stats import deflated_sharpe, psr, sharpe
from quantdesk.config import Costs, Screen
from quantdesk.strategies.library import Template
from quantdesk.types import BacktestResult, Metrics


@dataclass(frozen=True)
class Fold:
    train_start: int
    train_end: int      # exclusive
    test_start: int
    test_end: int       # exclusive


@dataclass
class WalkForwardDetail:
    """Everything walk_forward computed, for tests and reports. `result` is what walk_forward returns."""
    result: BacktestResult
    folds: list[Fold]
    fold_params: list[dict]
    oos_returns: pd.Series
    oos_position: pd.Series
    oos_trades: list[Trade]
    buy_hold_returns: pd.Series
    refit_window: tuple[int, int] | None


def make_folds(n_bars: int, train_bars: int, test_bars: int, embargo: int, start: int = 0) -> list[Fold]:
    folds: list[Fold] = []
    k = 0
    while True:
        tr0 = start + k * test_bars
        tr1 = tr0 + train_bars
        te0 = tr1 + embargo
        if te0 >= n_bars:
            break
        folds.append(Fold(tr0, tr1, te0, min(te0 + test_bars, n_bars)))
        k += 1
    return folds


def best_index(signals: list[np.ndarray], close_ret: np.ndarray, a: int, b: int, cost: float) -> int:
    """Index of the signal with the highest Sharpe on bars [a, b) simulated alone (flat at a). Reads only [a, b)."""
    best, best_sr = 0, -np.inf
    r = close_ret[a:b]
    for i, sig in enumerate(signals):
        sr = sharpe(strategy_returns(r, sig[a:b], cost))
        if sr > best_sr + 1e-12:
            best, best_sr = i, sr
    return best


def bars_since_entry(position: np.ndarray) -> int | None:
    """Bars since the current position turned on (0 = turned on at the last bar); None when flat."""
    p = np.asarray(position)
    if p.size == 0 or p[-1] == 0:
        return None
    off = np.flatnonzero(p == 0)
    on_at = int(off[-1]) + 1 if off.size else 0
    return int(p.size - 1 - on_at)


def _float_params(p: dict) -> dict[str, float]:
    return {k: float(v) for k, v in p.items()}


def _decay_ratio(oos: np.ndarray) -> float | None:
    if oos.size < 2:
        return None
    h = oos.size // 2
    older = float(np.prod(1.0 + oos[:h]) - 1.0)
    recent = float(np.prod(1.0 + oos[h:]) - 1.0)
    if abs(older) < 1e-12:
        return None
    return recent / older


def walk_forward_detail(symbol: str, bars: pd.DataFrame, template: Template, ctx: dict | None, costs: Costs,
                        screen: Screen, n_trials: int, sr_std: float,
                        signals: list[np.ndarray] | None = None) -> WalkForwardDetail:
    """Walk-forward with every intermediate. `signals` (aligned to template.grid_points()) may be precomputed."""
    ctx = ctx or {}
    grid = template.grid_points()
    if signals is None:
        signals = [template.signal(bars, p, ctx).to_numpy(dtype=float) for p in grid]
    n = len(bars)
    embargo = template.max_lookback()
    cost = cost_rate(costs)
    r = close_returns(bars["close"].to_numpy(dtype=float))
    folds = make_folds(n, screen.train_bars, screen.test_bars, embargo, start=embargo)

    fold_params: list[dict] = []
    pos = np.zeros(n)
    for f in folds:
        i = best_index(signals, r, f.train_start, f.train_end, cost)
        fold_params.append(grid[i])
        pos[f.test_start:f.test_end] = signals[i][f.test_start:f.test_end]

    empty = pd.Series(dtype=float)
    if folds:
        s0, s1 = folds[0].test_start, folds[-1].test_end
        oos_bars = bars.iloc[s0:s1]
        oos_pos = pd.Series(pos[s0:s1], index=oos_bars.index)
        oos_ret, trades = simulate(oos_bars, oos_pos, costs)
        bh_pos = pd.Series(1.0, index=oos_bars.index)
        bh_ret, bh_trades = simulate(oos_bars, bh_pos, costs)
        oos_m = metrics(oos_ret, trades, oos_pos)
        bh_m = metrics(bh_ret, bh_trades, bh_pos)
        a = oos_ret.to_numpy()
        p_val = psr(a, 0.0)
        dsr = deflated_sharpe(a, n_trials, sr_std)
        decay = _decay_ratio(a)
        oos_start, oos_end = oos_bars.index[0].date(), oos_bars.index[-1].date()
    else:
        oos_pos, oos_ret, bh_ret, trades = empty, empty, empty, []
        oos_m, bh_m = Metrics(), Metrics()
        p_val = dsr = 0.0
        decay = None
        oos_start = oos_end = None

    refit = None
    current_params: dict = {}
    current_position, since = 0, None
    if n > 0:
        a0 = max(0, n - screen.train_bars)
        refit = (a0, n)
        i = best_index(signals, r, a0, n, cost)
        current_params = grid[i]
        current_position = int(signals[i][-1] != 0)
        since = bars_since_entry(signals[i])

    result = BacktestResult(
        symbol=symbol,
        template=template.name,
        oos=oos_m,
        buy_hold_oos=bh_m,
        folds=len(folds),
        embargo_bars=embargo,
        n_trials=n_trials,
        sharpe_trials_std=sr_std,
        psr=p_val,
        deflated_sharpe=dsr,
        decay_ratio=decay,
        oos_start=oos_start,
        oos_end=oos_end,
        current_params=_float_params(current_params),
        current_position=current_position,
        bars_since_entry=since,
        fees_bps=costs.fee_bps + costs.slippage_bps,
    )
    return WalkForwardDetail(result, folds, fold_params, oos_ret, oos_pos, trades, bh_ret, refit)


def walk_forward(symbol: str, bars: pd.DataFrame, template: Template, ctx: dict | None, costs: Costs,
                 screen: Screen, n_trials: int, sr_std: float,
                 signals: list[np.ndarray] | None = None) -> BacktestResult:
    """Walk-forward out-of-sample backtest of one template. sr_std is the per-period (daily) std of trial Sharpes."""
    return walk_forward_detail(symbol, bars, template, ctx, costs, screen, n_trials, sr_std, signals).result
