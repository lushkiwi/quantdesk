"""Screen one symbol: walk-forward every template, deflate for the number of trials, flag fresh entries.

n_trials = total grid size across all templates. sr_std = std (ddof=1) of the per-period (daily) full-sample
Sharpe of every trial, each simulated with costs over the same window: from the largest lookback of any template
to the last bar, so no trial is diluted by its own warm-up zeros. Deterministic: no randomness anywhere.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from quantdesk.backtest.engine import close_returns, cost_rate, strategy_returns
from quantdesk.backtest.stats import sharpe
from quantdesk.backtest.walkforward import walk_forward
from quantdesk.config import Screen, Settings
from quantdesk.strategies.library import TEMPLATES, Template
from quantdesk.types import BacktestResult, ScreenResult


def trial_sharpes(bars: pd.DataFrame, signals: dict[str, list[np.ndarray]], cost: float, start: int) -> list[float]:
    """Per-period full-sample Sharpe of every trial on bars [start, end)."""
    r = close_returns(bars["close"].to_numpy(dtype=float))[start:]
    return [sharpe(strategy_returns(r, s[start:], cost), annualize=False)
            for sigs in signals.values() for s in sigs]


def evaluate_result(res: BacktestResult, screen: Screen) -> tuple[bool, str]:
    """Apply the candidate rule; returns (passed, one-line reason)."""
    checks = [
        (res.oos.sharpe >= screen.min_oos_sharpe, f"oos_sharpe {res.oos.sharpe:.2f} vs >= {screen.min_oos_sharpe:.2f}"),
        (res.deflated_sharpe >= screen.min_deflated_sharpe,
         f"deflated_sharpe {res.deflated_sharpe:.2f} vs >= {screen.min_deflated_sharpe:.2f}"),
        (res.oos.trades >= screen.min_oos_trades, f"oos_trades {res.oos.trades} vs >= {screen.min_oos_trades}"),
        (res.current_position == 1, "position long" if res.current_position == 1 else "position flat"),
    ]
    fresh = res.bars_since_entry is not None and res.bars_since_entry <= screen.fresh_entry_bars
    since = "n/a" if res.bars_since_entry is None else str(res.bars_since_entry)
    checks.append((fresh, f"bars_since_entry {since} vs <= {screen.fresh_entry_bars}"))
    passed = all(ok for ok, _ in checks)
    failed = [txt for ok, txt in checks if not ok]
    params = ", ".join(f"{k}={v:g}" for k, v in res.current_params.items())
    head = f"{res.template}: {'PASS' if passed else 'FAIL'}"
    body = "; ".join(txt for _, txt in checks) if passed else "failed " + "; ".join(failed)
    stats = (f" | folds {res.folds}, psr {res.psr:.2f}, oos_return {res.oos.total_return:+.1%} "
             f"vs buy_hold {res.buy_hold_oos.total_return:+.1%}, params {params or '-'}")
    return passed, (head + " - " + body + stats).replace("\n", " ")


def screen_symbol(symbol: str, bars: pd.DataFrame, ctx: dict | None, settings: Settings,
                  templates: dict[str, Template] | None = None) -> ScreenResult:
    """Walk-forward every template on one symbol and decide whether it is a candidate."""
    if len(bars) == 0:
        raise ValueError(f"{symbol}: no bars")
    ctx = ctx or {}
    templates = templates or TEMPLATES
    costs, screen = settings.costs, settings.screen
    signals = {name: [t.signal(bars, p, ctx).to_numpy(dtype=float) for p in t.grid_points()]
               for name, t in templates.items()}
    n_trials = sum(len(s) for s in signals.values())
    start = min(max(t.max_lookback() for t in templates.values()), max(len(bars) - 2, 0))
    srs = trial_sharpes(bars, signals, cost_rate(costs), start)
    sr_std = float(np.std(srs, ddof=1)) if len(srs) > 1 else 0.0

    results: list[BacktestResult] = []
    reasons: list[str] = []
    passing: list[BacktestResult] = []
    for name, t in templates.items():
        res = walk_forward(symbol, bars, t, ctx, costs, screen, n_trials, sr_std, signals=signals[name])
        ok, why = evaluate_result(res, screen)
        results.append(res)
        reasons.append(why)
        if ok:
            passing.append(res)
    best = max(passing, key=lambda r: r.deflated_sharpe).template if passing else None
    return ScreenResult(symbol=symbol, as_of=bars.index[-1].date(), results=results,
                        candidate=bool(passing), best=best, reasons=reasons)
