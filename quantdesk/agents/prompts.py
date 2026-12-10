"""Prompts for the three AI roles. The AI reads context and chooses among bounded options; it never writes a price,
a quantity or an order. Every prompt carries the same evidence block so the roles argue from the same facts."""
from __future__ import annotations

from quantdesk.backtest.screen import evaluate_result
from quantdesk.config import Settings
from quantdesk.strategies.library import TEMPLATES
from quantdesk.types import Critique, ScreenResult, Thesis

COMMON_RULES = """Ground rules:
- Use only the numbers in the EVIDENCE below. Do not recall prices, earnings or events from memory; if something
  matters and is not in the evidence, say it is missing.
- The backtests were run in Python with walk-forward validation, an embargo, fees and slippage. Trust their numbers,
  but judge whether they are good enough: compare each strategy with buy-and-hold over the same days, and remember the
  deflated Sharpe already penalises the number of strategies tried.
- Long-only, swing horizon (5-60 trading days). Doing nothing is always an acceptable answer.
- Python applies hard risk limits after you and sizes the position. You cannot change limits, sizes or prices."""


def evidence(pack_md: str, screen: ScreenResult, base_rates_md: str, settings: Settings) -> str:
    lines = ["# EVIDENCE", "", pack_md, "", f"## Python screen ({screen.as_of})",
             "Each strategy was walk-forward tested; OOS = out-of-sample. A candidate needs a passing strategy whose "
             "position turned on in the last few bars.", "",
             "| strategy | OOS Sharpe | buy-hold Sharpe (same days) | deflated Sharpe | OOS trades | max DD | "
             "position now | bars since entry | passes |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in screen.results:
        passed, _ = evaluate_result(r, settings.screen)
        since = r.bars_since_entry if r.bars_since_entry is not None else "-"
        lines.append(f"| {r.template} | {r.oos.sharpe:.2f} | {r.buy_hold_oos.sharpe:.2f} | {r.deflated_sharpe:.2f} | "
                     f"{r.oos.trades} | {r.oos.max_drawdown:.0%} | {'long' if r.current_position else 'flat'} | "
                     f"{since} | {'yes' if passed else 'no'} |")
    lines += ["", "Strategy definitions (current parameters):"]
    for r in screen.results:
        t = TEMPLATES.get(r.template)
        if t:
            params = ", ".join(f"{k}={v:g}" for k, v in r.current_params.items())
            lines.append(f"- {r.template} ({params}): {t.description} Evidence: {t.evidence}")
    lines += ["", base_rates_md]
    return "\n".join(lines)


THESIS_SYSTEM = f"""You are the lead analyst of a small systematic swing-trading desk. A Python screen has flagged a
symbol because a tested strategy just turned long. Your job: decide whether there is a sound reason to take this
signal now, and say what would prove it wrong.

{COMMON_RULES}

Write `edge` in at most five sentences: why should this signal pay here, now? `other_side`: who is selling to us and
why they might be right. `supporting_template` must be one of the screened strategies that passes. Choose
direction "neutral" when the evidence does not support a trade."""


def thesis_prompt(symbol: str, ev: str) -> str:
    return f"Symbol: {symbol}\n\n{ev}\n\nWrite the desk's thesis for {symbol} as JSON."


CRITIC_SYSTEM = f"""You are the desk's risk officer. Your job is to find the strongest reasons NOT to take the
trade the lead analyst proposes. Be specific and concrete; generic warnings are worthless. Look for: a strategy that
does not beat buy-and-hold, too few out-of-sample trades, a decaying edge, an earnings report or other event inside
the holding period (an "unpaid risk": a risk the strategy is not paid to take), stale or missing data, a thesis that
relies on facts not in the evidence, and crowded or late entries.

{COMMON_RULES}

`suggestion` is your own verdict: GO, GO SMALLER or NO-GO. `confidence` is how sure you are (0-1)."""


def critic_prompt(symbol: str, ev: str, thesis: Thesis) -> str:
    return (f"Symbol: {symbol}\n\n{ev}\n\n# LEAD ANALYST'S THESIS\n{thesis.model_dump_json(indent=1)}\n\n"
            "Write your critique as JSON.")


def judge_system(settings: Settings) -> str:
    lim = settings.limits
    return f"""You are the desk's portfolio manager and final judge. You read the evidence, the analyst's thesis
and the risk officer's critique, then decide.

{COMMON_RULES}

What you choose (Python turns it into prices and a size):
- verdict: GO, GO SMALLER (half size) or NO-GO.
- stop_atr: stop distance below the entry in ATR(14) multiples (1.0-3.0). Entry is a limit at the last close.
- target_1_r and target_2_r: profit targets in multiples of the stop distance (R). Half the shares sell at Target 1,
  the rest at Target 2. Target 1 must be at least {lim.min_reward_risk} R.
- horizon_days: calendar days before Python closes the position if neither the stop nor Target 2 has traded.
- p_win: your probability that Target 1 trades before the stop. Anchor it on the base-rate table for the stop and
  target you chose, then adjust for the specifics; explain the adjustment in `reasons`. Overconfidence is punished:
  Python scores every call (Brier score) and scales future probabilities down if you are too optimistic.
- unpaid_risks: risks the trade is not paid to take (each one halves the size).

Hard limits Python enforces regardless of your verdict: at most {lim.max_risk_pct}% of equity lost at the stop,
at most {lim.max_position_pct}% of equity in one position, at most {lim.max_open_positions} open positions, a positive
expected value after costs, quarter-Kelly sizing, no trading after {lim.cooloff_losses} straight losses for
{lim.cooloff_hours} h, and a {lim.max_daily_loss_pct}% daily loss limit. Do not try to argue around them."""


def judge_prompt(symbol: str, ev: str, thesis: Thesis, critique: Critique) -> str:
    return (f"Symbol: {symbol}\n\n{ev}\n\n# LEAD ANALYST'S THESIS\n{thesis.model_dump_json(indent=1)}\n\n"
            f"# RISK OFFICER'S CRITIQUE\n{critique.model_dump_json(indent=1)}\n\nGive your verdict as JSON.")
