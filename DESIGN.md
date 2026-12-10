# quantdesk design

Python screens and backtests. AI reads context and judges. Python sizes and enforces limits. Alpaca PAPER executes.
The AI never writes a price, a quantity or an order; it chooses among bounded options and Python computes the rest.

```
scan (after the close, weekdays)
  for each symbol in config.universe:
    data     Alpaca daily bars (10y, adjusted) + benchmark (SPY); metrics in Python
    screen   every strategy template, walk-forward with an embargo, fees + slippage, deflated Sharpe
             -> candidate if a template passes and its position turned on within the last few bars
  for up to budget.max_ai_candidates_per_run candidates (best deflated Sharpe first):
    context  Alpaca news, SEC EDGAR filings + Form 4 (if SEC_USER_AGENT), earnings dates (yfinance)
    thesis   roles.thesis  (Gemini 4 Neon, API key)    -> Thesis JSON
    critic   roles.critic  (Claude Sonnet, claude -p)   -> Critique JSON (sees thesis + data, argues against)
    judge    roles.judge   (Claude Opus, claude -p)     -> Verdict JSON (bounded: stop_atr, target R, p_win)
    rules    Python hard limits -> final verdict (stricter of judge and rules) + OrderPlan (qty, prices)
    order    Alpaca PAPER bracket orders (GTC), Python guard re-checks the plan first
  baseline  every candidate also gets a no-AI decision (fixed levels, same rules) -> shadow book only
  journal   every decision, order and LLM call goes into data/quantdesk.db
reconcile (10:00 ET, weekdays)
  cancel entries past entry_expires; close positions past time_stop; record fills
score
  shadow-book outcomes for AI and baseline decisions from later bars; hit rate, mean R, Brier, calibration, vs SPY
```

## Conventions (all modules)
- Python 3.12, pandas 3.x (copy-on-write; do not rely on chained assignment), numpy 2.x, pydantic 2, httpx.
- Shared types live in `quantdesk/types.py`. Do not change existing fields there; if you need a new shared type, put it
  in your own module and say so in your report.
- Settings come from `quantdesk.config.load()` (`Settings`, `Limits`, `Costs`, `Screen`, `Budget`). Never hard-code limits.
- Bars DataFrame: DatetimeIndex tz-naive (NY trading date at 00:00), ascending, unique, columns
  `open high low close volume` (float). Adjusted for splits and dividends.
- No look-ahead: a signal or metric for bar t may only use rows <= t. Positions decided at the close of t earn the
  return from close t to close t+1.
- v1 is long-only.
- Network code: httpx with timeouts, retry on 429/5xx with backoff (max 3), never on 4xx. Never print or log keys.
- Tests: pytest under `tests/`, no network by default. Tests that hit real services are marked `@pytest.mark.live`
  and are skipped unless run with `-m live`. Run tests with `.venv/bin/python -m pytest`.
- Keep modules small and readable. Docstrings say what and why; no filler comments.

## Module contracts

### quantdesk/data/  (data layer)
- `alpaca.py` — `AlpacaData(key, secret, cache_dir)`
  - `daily_bars(symbol, start: date, end: date | None = None) -> pd.DataFrame` from
    `https://data.alpaca.markets/v2/stocks/bars` (timeframe=1Day, adjustment=all, feed=sip, limit=10000, paginate
    with next_page_token). Timestamps are UTC midnight-ish (`2026-11-27T05:00:00Z`); convert to the America/New_York
    date. Drop a bar dated today (NY) unless NY time >= 16:15 (partial bar). CSV cache per symbol in
    `cache_dir/bars/`; refresh by refetching from (last cached date - 7 days) and merging; adjustments can change
    history, so if the overlap disagrees by > 0.5% refetch the full range.
  - `news(symbol, days=14, limit=20) -> list[NewsItem]` from `https://data.alpaca.markets/v1beta1/news`.
- `metrics.py` — pure functions `sma ema rsi atr` (RSI and ATR use Wilder smoothing), and
  `compute_metrics(bars, bench=None) -> dict[str, float]` with keys:
  `last_close ret_1d ret_5d ret_20d ret_60d ret_250d sma20 sma50 sma200 rsi14 atr14 atr14_pct vol20_ann vol250_ann
  max_dd_250 high_52w low_52w adv20_usd` and, with a benchmark, `rel_ret_60d beta_250`.
- `edgar.py` — `Edgar(user_agent, cache_dir)`; empty user_agent -> every method returns empty results plus a warning.
  `recent_filings(symbol, days=30) -> list[Filing]` (forms 8-K, 10-Q, 10-K, 4, S-1, SC 13D/G) via
  `https://www.sec.gov/files/company_tickers.json` (CIK map, cached a week) and
  `https://data.sec.gov/submissions/CIK##########.json`. `insider_summary(symbol, days=90) -> InsiderSummary`:
  parse up to 20 recent Form 4 XML documents, count open-market buys (code P) and sells (code S) and net shares.
  ETFs and unknown symbols -> empty. Stay under 10 requests/second.
- `earnings.py` — `earnings(symbol) -> tuple[date | None, list[EarningsEvent]]` (next date, last ~12 reports with
  surprise %) via yfinance `Ticker.get_earnings_dates`. Never raises: returns `(None, [])` on any failure or for ETFs.
- `pack.py` — `build_pack(symbol, bars, bench_bars, news=(), filings=(), insider=None, next_earnings=None,
  earnings_history=()) -> DataPack` and `render_pack(pack) -> str`: compact Markdown for prompts (target < 2,500
  tokens), every number with its as-of date and source.

### quantdesk/strategies/ and quantdesk/backtest/  (pure Python, no network)
- `strategies/library.py` — `Template` (name, description, evidence, grid: dict[str, list], `lookback(params)`,
  `signal(bars, params, ctx) -> pd.Series[int]` of 0/1 decided at each close). `ctx` is a dict that may hold
  `bench` (benchmark bars) and `earnings` (list[EarningsEvent]). `TEMPLATES: dict[str, Template]`:
  - `trend_sma` long while close > SMA(slow) and SMA(fast) > SMA(slow). grid fast [20, 50], slow [100, 200].
    (Faber 2007, "A Quantitative Approach to Tactical Asset Allocation")
  - `tsmom` long while the trailing `lookback`-day return > 0. grid lookback [63, 126, 252].
    (Moskowitz, Ooi & Pedersen 2012, "Time series momentum")
  - `donchian_breakout` enter on close > highest high of the prior `entry` bars, exit on close < lowest low of the
    prior `exit` bars. grid entry [20, 55], exit [10, 20]. (classic trend following)
  - `rel_strength` long while the `lookback`-day return minus the benchmark's > 0 and close > SMA(trend).
    grid lookback [63, 126], trend [50, 200]. (Jegadeesh & Titman 1993, momentum; relative version)
  - `pullback_in_trend` close > SMA200 and RSI(`rsi_len`) < `entry_rsi` -> enter; exit when close > SMA5 or after
    `max_hold` bars. grid rsi_len [2, 3], entry_rsi [10, 25], max_hold [5, 10]. (short-term reversal inside trend)
  - `pead` after an earnings report with surprise_pct >= `min_surprise` and a positive next-day return, long for
    `hold` bars. grid min_surprise [2, 5], hold [20, 40]. (Bernard & Thomas 1989) Zero signal without earnings data.
- `backtest/engine.py` — `simulate(bars, position, costs) -> tuple[pd.Series, list[Trade]]`: daily strategy returns
  (position[t-1] * close-to-close return[t], minus (fee_bps + slippage_bps)/1e4 * |position[t] - position[t-1]|
  charged on day t) and completed trades (entry date, exit date, return, bars held).
  `metrics(returns, trades) -> Metrics`.
- `backtest/stats.py` — `sharpe`, `psr(returns, sr_benchmark=0)`, `expected_max_sharpe(n_trials, sr_std)`,
  `deflated_sharpe(returns, n_trials, sr_std)` (Bailey & López de Prado 2014; per-period Sharpe in the formulas,
  skew and kurtosis from the returns).
- `backtest/walkforward.py` — `walk_forward(symbol, bars, template, ctx, costs, screen: Screen, n_trials, sr_std)
  -> BacktestResult`. Embargo = max lookback over the template's grid. Rolling folds: train on `train_bars`, skip
  `embargo` bars, test on the next `test_bars`, step `test_bars`. In each fold pick the grid point with the best train
  Sharpe and apply it to the test window. Stitch OOS returns; buy-and-hold on the same OOS days; decay ratio
  (recent half OOS total return / older half). Refit on the most recent `train_bars` for `current_params`,
  `current_position` and `bars_since_entry`.
- `backtest/screen.py` — `screen_symbol(symbol, bars, ctx, settings) -> ScreenResult`. `n_trials` = total grid size
  across all templates; `sr_std` = std of the per-trial full-sample Sharpes. Candidate when a result has
  oos.sharpe >= min_oos_sharpe, deflated_sharpe >= min_deflated_sharpe, oos.trades >= min_oos_trades,
  current_position == 1 and bars_since_entry <= fresh_entry_bars. `best` = passing result with the highest deflated
  Sharpe. `reasons` explains every template's pass/fail in one line each.

### quantdesk/llm/  (model backends)
- `base.py` — `LLMError(Exception)` with `.call: LLMCall` and `.kind` in {"limit", "auth", "budget", "timeout",
  "invalid", "other"}; `BudgetExceeded(LLMError)`; `schema_for(model_cls) -> dict`: JSON schema with `$ref`s
  inlined, suitable for both backends.
- `prices.py` — USD per 1M tokens (input, output) by model and date: gemini-4-hydrogen 1.50/7.50,
  gemini-4-neon 3/15, gemini-4-argon and gemini-4-carbon 2/10 until 2026-11-30 then 4/20, gemini-3.8-flash
  0.75/3.75 until 2026-12-31 then 1.50/7.50. Thinking tokens bill as output.
- `gemini_api.py` — REST `generateContent` with `x-goog-api-key`, structured JSON output enforced by a schema,
  usage from `usageMetadata` (prompt, candidates, thoughts, cached), cost from `prices.py`, `billed=True`.
  Retry 429/500/503; 402 (prepaid credit gone) is kind "budget"; 400/403 never retried.
- `claude_cli.py` — runs `claude -p` with `--model M --tools "" --output-format json --no-session-persistence
  --system-prompt S --json-schema J --strict-mcp-config --setting-sources "" --disable-slash-commands`, prompt passed
  on stdin (verify this works), cwd an empty temp dir, environment WITHOUT `ANTHROPIC_API_KEY` /
  `ANTHROPIC_AUTH_TOKEN` (so it uses the user's Claude plan, never API billing). Parse `structured_output`,
  `usage`, `total_cost_usd` (notional: `billed=False`). Usage-limit / rate-limit messages -> kind "limit";
  "Not logged in" -> kind "auth". Never use `--bare` (it requires an API key).
- `ledger.py` — `Ledger(path)` appends every `LLMCall` with a timestamp to JSONL; `spent_usd(since)` sums billed
  calls only.
- `router.py` — `LLM(settings, ledger, run_id)`. `ask(role, system, prompt, schema_cls) -> tuple[obj, LLMCall]`:
  backend from `settings.roles[role]`; before a billed call, raise `BudgetExceeded` if this run or today has reached
  `budget.max_usd_per_run` / `max_usd_per_day`; validate the reply with pydantic and retry once with the validation
  error appended; record every attempt in the ledger. `dry_run=True` returns `None` and a zero-cost call.

### quantdesk/risk/  (hard rules; port from repo/gemini_tradingagents/rules.py and laws.py, MIT, credit them)
- `levels.py` — `plan_levels(last_close, atr14, verdict_like) -> (entry, stop, target_1, target_2)`: entry = last
  close (limit), stop = entry - stop_atr * ATR, R = entry - stop, T1 = entry + target_1_r * R,
  T2 = entry + target_2_r * R; prices rounded to cents (stop rounded down, targets rounded to the nearest cent).
- `rules.py` — `evaluate(pack, judge_label, p_win | None, stop_atr, target_1_r, target_2_r, horizon_days,
  unpaid_risks, account: AccountState, history: HistoryState, settings, source, run_id, today) -> Decision`.
  Checks (each a `RuleCheck`, all recorded): kill switch file at ROOT/<limits.kill_switch>; data age; daily loss
  limit (equity vs last_equity); max open positions and gross exposure; no existing position or open order in the
  symbol; reward:risk of T1 >= min_reward_risk; stop >= min_stop_atr ATR; entry gap; earnings inside
  horizon + buffer -> unpaid risk; any unpaid risk -> half size (once, not compounding); cool-off after
  `cooloff_losses` consecutive losses within `cooloff_hours`; EV after costs > 0 using p = p_win *
  calibration_scale - p_margin (skip with an "ok" note when p_win is None, i.e. the baseline); quarter-Kelly cap on
  risk. Sizing: qty = floor of the minimum of risk cap / (entry - stop), position cap / entry, ADV cap / entry,
  gap-stress cap, Kelly cap; qty < 1 -> NO-GO. Final = stricter(judge_label, rules label). Builds the `OrderPlan`
  (time_stop = today + horizon_days calendar days rounded to a weekday, entry_expires = 2 weekdays after today).

### quantdesk/broker/ + journal + shadow + score
- `broker/alpaca_paper.py` — `AlpacaPaper(key, secret)`; base URL is the constant
  `https://paper-api.alpaca.markets` and nothing else (assert it). `account_state() -> AccountState`, `clock()`,
  `is_tradable(symbol)`, `submit(plan) -> list[dict]`: two bracket orders (limit entry, `time_in_force=gtc`, half
  the shares take profit at T1, the rest at T2; qty 1 -> one bracket to T2), `client_order_id` =
  `qd-{run_id}-{symbol}-{n}`. `guard(plan, orders, account) -> str | None` re-checks every order field against the
  plan, the paper URL, no existing position/open order, and the position cap; `submit` refuses if guard fails.
  `cancel_expired_entries(today, plans)`, `close_time_stopped(today, plans)` (cancel the symbol's open orders, then
  close the position; only when the market is open). `fills(since)` for the journal.
- `journal.py` — SQLite at `data/quantdesk.db`: `runs`, `decisions` (Decision JSON + key columns), `orders`
  (Alpaca ids, status). Functions to record and read them; `open_plans(source)`.
- `shadow.py` — `simulate_plan(plan, bars_after) -> Outcome` (status open | unfilled | win | loss | time_stop,
  entry/exit dates, r_multiple): limit fill when low <= entry at price min(open, entry); after the fill, if a bar
  touches both stop and a target, the stop wins; half the position exits at T1, the rest at T2 or the stop
  (stop moves nowhere); time stop exits at that day's close; unfilled after entry_expires.
- `score.py` — `report(journal, bars_fn) -> str` comparing AI vs baseline vs SPY buy-and-hold over the same
  dates: decisions, fills, resolved, win rate, mean and total R, Brier score and a calibration table for AI p_win.
  `history_state(journal, bars_fn) -> HistoryState` for the rules (calibration only once >= 20 resolved AI calls;
  the scale is min(1, hit rate / mean p)).
