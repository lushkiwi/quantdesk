# quantdesk

A small, honest swing-trading research desk that trades an Alpaca **paper** account, and measures whether its AI
actually helps.

Python screens 120 US stocks and ETFs with published strategies and walk-forward backtests. For each fresh signal,
Gemini writes a thesis, Claude Sonnet argues against it and Claude Opus judges. Then Python, not the AI, applies the
hard risk rules, sizes the trade and places the bracket order. A no-AI baseline takes the same signals with fixed
levels in a shadow book, so the scorecard shows what the models add, if anything.

**The AI never writes a price, a quantity or an order.** It picks from bounded options (stop in ATR, targets in R,
probability of winning); Python computes everything else and can only make a decision stricter.

> Paper trading and research only. Not financial advice. The broker client refuses any endpoint except Alpaca's
> paper API.

## Pipeline

```
after the close, weekdays (launchd → `quantdesk auto`)
  screen    120 symbols × 6 published strategies, walk-forward with an embargo, fees + slippage, deflated Sharpe
            → candidate when a strategy passes and its position just turned on
  evidence  Alpaca bars and news, SEC EDGAR filings + Form 4 insider trades, earnings dates; every number dated
  thesis    Gemini 4 Neon   (Gemini API)       why take this signal now? who is on the other side? what proves it wrong?
  critic    Claude Sonnet   (claude -p)        the strongest case against, missing data, unpaid risks
  judge     Claude Opus     (claude -p)        GO / GO SMALLER / NO-GO, stop in ATR, targets in R, p_win
  rules     Python hard limits → final verdict (stricter of judge and rules) → share count and prices
  order     Alpaca PAPER bracket orders (GTC), re-checked field by field by a Python guard
  baseline  the same candidate with fixed levels and no AI → shadow book only
mid-morning: reconcile (cancel stale entries, close positions past their time stop)
```

See [`docs/example-report.md`](docs/example-report.md) for a real report from one run: the thesis, the critique,
the verdict and the full hard-rules table that turned a "GO SMALLER" into 2 shares.
[`DESIGN.md`](DESIGN.md) has the module contracts.

## Hard rules (Python, after the judge; they can only block or shrink)

- Kill switch file · data no older than 4 days · 2% daily loss limit · cool-off after 3 straight losses
- At most 5 open positions and 100% gross exposure · no second order in a symbol
- Target 1 ≥ 1.5 R · stop ≥ 1 ATR · entry within 3% of the last close
- Earnings inside the holding period, or any risk the critic or judge flags as "unpaid", halves the size (once)
- Positive expected value after costs, using p_win minus a 5-point margin, scaled by measured calibration once
  20 calls have resolved
- Size = the smallest of: quarter Kelly, 1% of equity lost at the stop, 20% of equity per position, 1% of 20-day
  dollar volume, and a 2-ATR gap through the stop costing ≤ 3% of equity
- A risk-officer NO-GO with confidence ≥ 0.7 caps the judge at GO SMALLER. Any AI failure (rate limit, timeout,
  invalid JSON, budget) is a NO-GO.

## Measuring the AI against a no-AI baseline

Every candidate gets two decisions: the AI's, and a baseline's that uses the same screen and the same hard rules but
fixed levels (stop 2 ATR, targets 1.5 R and 3 R, 28-day time stop) and no model at all. Only the AI's is sent to
Alpaca; both go into a shadow book that replays later daily bars conservatively (a bar that touches both the stop and
a target counts as a stop; fees and slippage included). `quantdesk score` reports win rate, mean R and total R for
each, the AI's calibration (Brier score, predicted vs actual p_win) and SPY over the same period.

If the AI column does not beat the baseline column after a few months, the models are not earning their keep.

## The screen

Strategies (`quantdesk/strategies/library.py`): `trend_sma` (Faber 2007), `tsmom` (Moskowitz, Ooi & Pedersen 2012),
`donchian_breakout`, `rel_strength` (Jegadeesh & Titman 1993, relative to SPY), `pullback_in_trend` (short-term
reversal inside a trend), `pead` (Bernard & Thomas 1989; needs earnings history, so stocks only).

Each is walk-forward tested on ~10 years of daily bars: parameters chosen on a 2-year training window, an embargo
of the longest lookback, then 6 months out of sample, rolling. A candidate needs an out-of-sample Sharpe ≥ 0.3, a
deflated Sharpe ≥ 0.8 (Bailey & López de Prado 2014, discounting for the 27 parameter sets tried), ≥ 10
out-of-sample trades, and a position that turned on in the last 5 bars. On pure random walks about 4% of series pass
at 0.8 (about 30% at 0.5).

The judge also gets **base rates**: how often Target 1 traded before the stop after that strategy's past entries,
for a grid of stops and targets. They are usually sobering: trend strategies earn on long holds, and a 2-6 week
bracket cuts that short.

## Status

Early. The desk has run on a schedule since late November 2026. Most days produce no trade, and telling skill
from luck needs on the order of 100 resolved trades, which with this universe is many months away. At the time of
writing a handful of AI trades are open and none has resolved, so there is no verdict yet on whether the AI beats
the baseline. Run `.venv/bin/quantdesk score` for current numbers. Paper fills are kinder than real ones.

## Setup

Requires Python 3.11+, macOS for the launchd schedule (everything else is portable), an Alpaca paper account, a
Gemini API key with billing, and [Claude Code](https://claude.com/claude-code) signed in (the critic and judge run
through `claude -p` on your Claude plan, not an API key).

```
python3 -m venv .venv && .venv/bin/pip install -e '.[earnings,dev]'
cp .env.example .env                    # then fill in the keys
.venv/bin/quantdesk doctor              # checks keys, services, budget and schedule; no model calls
.venv/bin/quantdesk screen              # Python screen only, free
```

## Commands

```
.venv/bin/quantdesk doctor              keys, services, budget, schedule (no model calls)
.venv/bin/quantdesk screen [SYM ...]    Python screen only (free)
.venv/bin/quantdesk research MSFT       full AI analysis of one symbol; report only, nothing journaled or sent
.venv/bin/quantdesk scan                the daily job (add --no-send, --dry-run, --symbols A,B)
.venv/bin/quantdesk reconcile           sync orders, cancel stale entries, enforce time stops
.venv/bin/quantdesk status              PAPER account, positions, open orders, open plans
.venv/bin/quantdesk score               AI vs baseline vs SPY scorecard
.venv/bin/quantdesk dashboard [--open]  one-page HTML dashboard (data/dashboard.html)
.venv/bin/quantdesk kill | unkill       kill switch: blocks every new trade
.venv/bin/quantdesk schedule install | uninstall | status
```

Reports go to `reports/`, the journal to `data/quantdesk.db` (SQLite), every model call to
`data/llm_ledger.jsonl`, scheduler output to `data/logs/auto.log`. None of these are committed.

## Settings

`config.toml` holds the universe, the model for each role, limits, costs, screen thresholds and the budget. `.env`
holds secrets (`GEMINI_API_KEY`, `ALPACA_KEY`, `ALPACA_SECRET`, optional `SEC_USER_AGENT`). The AI can change
neither.

- **Budget:** Gemini spend stops at `max_usd_per_run` ($1.50) and `max_usd_per_day` ($3.00); at most
  `max_ai_candidates_per_run` (6) symbols go to the models per scan. A Neon thesis costs about $0.09-0.17.
- **Claude:** `claude -p` runs on your Claude plan's limits, never an API key: `ANTHROPIC_API_KEY` is removed from
  its environment and it runs with tools, MCP servers, settings and slash commands off, so each call carries ~1K
  tokens of overhead instead of ~150K. A critic + judge pair uses roughly 25-45K tokens. If a limit is hit, that symbol is a
  NO-GO for the day.
- **SEC EDGAR:** set `SEC_USER_AGENT="quantdesk you@example.com"` in `.env` to add filings and Form 4 insider
  activity to the evidence. The SEC requires a contact in the User-Agent.

The account is under $25k, so pattern-day-trader rules can apply if a stop or target fills the same day as the entry.

## Tests

```
.venv/bin/python -m pytest              # offline: 369 tests, about 2 seconds
.venv/bin/python -m pytest -m live      # hits Alpaca, Gemini and claude -p (small cost)
```

Stack: Python 3.12, pandas, numpy, pydantic, httpx, SQLite, pytest; Alpaca market data and paper trading API;
Gemini API; Claude Code CLI; launchd.

Research and paper trading only. Not financial advice. See [NOTICE](NOTICE) for credits.
