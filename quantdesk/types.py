"""Shared data types. Every module imports from here; nothing here does I/O.

Conventions
- Bars: pandas DataFrame, DatetimeIndex (tz-naive, one row per trading day, ascending), float columns
  open, high, low, close, volume. Prices are split/dividend adjusted.
- Dates are datetime.date. Money is USD floats. Percentages are expressed as fractions (0.01 == 1%)
  unless the field name ends in _pct.
- v1 is long-only: a position is 0 (flat) or 1 (long).
"""
from __future__ import annotations

from datetime import date, datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field

VerdictLabel = Literal["GO", "GO SMALLER", "NO-GO"]
VERDICT_ORDER = {"NO-GO": 0, "GO SMALLER": 1, "GO": 2}


def stricter(a: VerdictLabel, b: VerdictLabel) -> VerdictLabel:
    return a if VERDICT_ORDER[a] <= VERDICT_ORDER[b] else b


# ---------------------------------------------------------------- data
class NewsItem(BaseModel):
    time: datetime
    headline: str
    summary: str = ""
    source: str = ""
    url: str = ""


class Filing(BaseModel):
    form: str                 # e.g. "8-K", "10-Q", "4"
    filed: date
    title: str = ""
    url: str = ""


class InsiderSummary(BaseModel):
    window_days: int
    buys: int = 0
    sells: int = 0
    net_shares: float = 0.0
    notes: list[str] = Field(default_factory=list)


class EarningsEvent(BaseModel):
    date: date
    eps_estimate: Optional[float] = None
    eps_actual: Optional[float] = None
    surprise_pct: Optional[float] = None   # percent, e.g. 5.2 means +5.2%


class DataPack(BaseModel):
    symbol: str
    as_of: date                             # date of the last bar
    last_close: float
    metrics: dict[str, float]               # see data/metrics.py for keys
    benchmark: str = "SPY"
    benchmark_metrics: dict[str, float] = Field(default_factory=dict)
    news: list[NewsItem] = Field(default_factory=list)
    filings: list[Filing] = Field(default_factory=list)
    insider: Optional[InsiderSummary] = None
    next_earnings: Optional[date] = None
    earnings_history: list[EarningsEvent] = Field(default_factory=list)
    sources: dict[str, str] = Field(default_factory=dict)   # field -> where it came from
    warnings: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------- backtest
class Metrics(BaseModel):
    total_return: float = 0.0
    cagr: float = 0.0
    sharpe: float = 0.0          # annualized, daily returns, rf = 0
    max_drawdown: float = 0.0    # negative fraction, e.g. -0.25
    trades: int = 0              # completed round trips
    win_rate: float = 0.0
    profit_factor: float = 0.0
    exposure: float = 0.0        # fraction of days in the market
    avg_hold_days: float = 0.0
    days: int = 0


class StrategyChoice(BaseModel):
    template: str                            # key in strategies.library.TEMPLATES
    params: dict[str, float] = Field(default_factory=dict)


class BacktestResult(BaseModel):
    symbol: str
    template: str
    oos: Metrics                             # stitched out-of-sample folds
    buy_hold_oos: Metrics                    # same OOS days, buy and hold
    folds: int
    embargo_bars: int
    n_trials: int                            # parameter sets tried across the whole screen
    sharpe_trials_std: float = 0.0           # std of trial Sharpes (for the deflated Sharpe)
    psr: float = 0.0                         # probabilistic Sharpe ratio vs 0
    deflated_sharpe: float = 0.0             # probability the OOS Sharpe beats the best-of-n_trials luck
    decay_ratio: Optional[float] = None      # recent-half OOS return / older-half OOS return
    oos_start: Optional[date] = None
    oos_end: Optional[date] = None
    current_params: dict[str, float] = Field(default_factory=dict)  # params chosen in the last fold
    current_position: int = 0                # signal on the last bar with current_params
    bars_since_entry: Optional[int] = None   # bars since the current position turned on (None if flat)
    fees_bps: float = 0.0


class ScreenResult(BaseModel):
    symbol: str
    as_of: date
    results: list[BacktestResult]
    candidate: bool                          # any template passes the screen with a fresh entry
    best: Optional[str] = None               # template name of the best passing result
    reasons: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------- AI outputs (validated JSON)
class Thesis(BaseModel):
    direction: Literal["long", "neutral"]
    horizon_days: int = Field(ge=5, le=60)
    thesis: str
    edge: str                                 # why this should work, <= 5 sentences
    other_side: str                           # who is on the other side and why
    supporting_template: str                  # which screened template the thesis relies on
    catalysts: list[str] = Field(default_factory=list)
    key_risks: list[str] = Field(default_factory=list)
    invalidation: str


class Critique(BaseModel):
    strongest_bear_case: str
    flaws: list[str] = Field(default_factory=list)
    data_concerns: list[str] = Field(default_factory=list)
    unpaid_risks: list[str] = Field(default_factory=list)     # e.g. earnings inside the horizon
    suggestion: VerdictLabel
    confidence: float = Field(ge=0, le=1)


class Verdict(BaseModel):
    verdict: VerdictLabel
    p_win: float = Field(ge=0, le=1)          # probability Target 1 trades before the stop
    stop_atr: float = Field(ge=1.0, le=3.0)   # stop distance in ATR(14) multiples
    target_1_r: float = Field(ge=1.0, le=3.0) # Target 1 in R multiples
    target_2_r: float = Field(ge=1.5, le=5.0) # Target 2 in R multiples
    horizon_days: int = Field(ge=5, le=60)
    reasons: list[str]
    unpaid_risks: list[str] = Field(default_factory=list)
    agree_with_critic: bool


# ---------------------------------------------------------------- risk + orders
class RuleCheck(BaseModel):
    name: str
    passed: bool
    effect: Literal["ok", "block", "half", "cap"] = "ok"
    detail: str = ""


class OrderPlan(BaseModel):
    symbol: str
    side: Literal["buy"] = "buy"
    qty: int
    entry: float                  # limit price
    stop: float
    target_1: float
    target_2: float
    risk_usd: float               # qty * (entry - stop)
    notional: float               # qty * entry
    time_stop: date               # close the position at the close on/after this date
    entry_expires: date           # cancel the entry if unfilled after this date
    source: Literal["ai", "baseline"] = "ai"
    run_id: str = ""


class Decision(BaseModel):
    run_id: str
    symbol: str
    as_of: date
    source: Literal["ai", "baseline"]
    final: VerdictLabel
    rule_checks: list[RuleCheck] = Field(default_factory=list)
    plan: Optional[OrderPlan] = None
    p_win: Optional[float] = None
    template: Optional[str] = None
    notes: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------- LLM accounting
class LLMCall(BaseModel):
    role: str
    backend: str                  # "gemini_api" | "claude_cli"
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    usd: float = 0.0              # real spend for API backends; notional for subscription backends
    billed: bool = True           # False when it draws on a subscription instead of money
    seconds: float = 0.0
    ok: bool = True
    error: str = ""


# ---------------------------------------------------------------- state the risk rules read
class AccountState(BaseModel):
    equity: float
    last_equity: float                        # equity at the previous close (Alpaca account.last_equity)
    positions: dict[str, float] = Field(default_factory=dict)       # symbol -> market value (abs)
    open_order_symbols: list[str] = Field(default_factory=list)     # symbols with any open order
    open_order_notional: dict[str, float] = Field(default_factory=dict)  # symbol -> qty * limit of open entries


class HistoryState(BaseModel):
    consecutive_losses: int = 0               # resolved AI calls, newest first, until the first non-loss
    last_loss_time: Optional[datetime] = None
    resolved_calls: int = 0
    calibration_scale: float = 1.0            # <= 1.0; multiply p_win by this (hit rate / mean predicted p)
