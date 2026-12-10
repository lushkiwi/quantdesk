"""Hard risk rules and position sizing. The AI can only make a trade smaller or block it, never larger.

`evaluate` runs every check in a fixed order, records each one as a `RuleCheck` (pass or fail), sizes the trade
from limits in `config.Limits` / `config.Costs`, and returns a `Decision`. The final label is the stricter of the
judge's label and the rules' label; a NO-GO decision carries no plan.

The math checks (EV after costs, quarter Kelly, gap stress, ADV cap, cool-off, calibration) are adapted from
github.com/51bodila/Gemini-TradingAgents (gemini_tradingagents/rules.py and laws.py), MIT License,
Copyright (c) 2026 gemini-tradingagents contributors. The laws that read free-text AI fields were dropped.

v1 ignores US market holidays when it moves time_stop and entry_expires to weekdays.
"""
from __future__ import annotations

import math
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable, Optional

from quantdesk import config
from quantdesk.risk.levels import plan_levels, verdict_bounds
from quantdesk.types import (
    VERDICT_ORDER,
    AccountState,
    DataPack,
    Decision,
    HistoryState,
    OrderPlan,
    RuleCheck,
    VerdictLabel,
    stricter,
)

CHECK_ORDER = (
    "kill_switch", "inputs", "data_age", "daily_loss", "open_positions", "gross_exposure", "symbol_clear",
    "levels", "reward_risk", "stop_distance", "entry_gap", "earnings", "unpaid_risks", "cooloff",
    "calibration", "expected_value", "kelly",
    "cap_risk", "cap_position", "cap_liquidity", "cap_gap_stress", "cap_exposure", "quantity",
)
HOLIDAY_NOTE = "time_stop and entry_expires skip weekends only; US market holidays are ignored in v1"
EV_NOTE = ("optimistic: assumes the T2 half reaches T2 whenever T1 is hit (in practice it may stop out or time out "
           "after T1)")


# ---------------------------------------------------------------- pure helpers
def costs_r(entry: float, stop: float, fee_bps: float, slippage_bps: float) -> float:
    """Round-trip fees + slippage in R units."""
    return 2 * (fee_bps + slippage_bps) / 1e4 * entry / (entry - stop)


def adjusted_p(p_win: float, calibration_scale: float, p_margin: float) -> float:
    """clamp(p_win * scale - margin, 0, 1). The scale is clamped to [0, 1] so the record can only lower p."""
    scale = min(1.0, max(0.0, calibration_scale))
    return min(1.0, max(0.0, p_win * scale - p_margin))


def expected_value_r(p: float, avg_win_r: float, cost_r: float) -> float:
    """EV in R: win avg_win_r with probability p, lose 1R otherwise, pay costs either way."""
    return p * avg_win_r - (1 - p) * 1.0 - cost_r


def kelly(p: float, b: float) -> float:
    """Full Kelly fraction for a bet that wins b R with probability p and loses 1 R otherwise."""
    return p - (1 - p) / b


def time_stop_date(today: date, horizon_days: int) -> date:
    """today + horizon_days calendar days, moved forward to a weekday."""
    d = today + timedelta(days=horizon_days)
    while d.weekday() >= 5:
        d += timedelta(days=1)
    return d


def entry_expiry_date(today: date) -> date:
    """The second weekday after today."""
    d, n = today, 0
    while n < 2:
        d += timedelta(days=1)
        if d.weekday() < 5:
            n += 1
    return d


def rules_label(checks: Iterable[RuleCheck]) -> VerdictLabel:
    effects = {c.effect for c in checks}
    if "block" in effects:
        return "NO-GO"
    if "half" in effects:
        return "GO SMALLER"
    return "GO"


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _aware(t: datetime) -> datetime:
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


# ---------------------------------------------------------------- evaluate
def evaluate(
    pack: DataPack,
    judge_label: VerdictLabel,
    p_win: Optional[float],
    stop_atr: float,
    target_1_r: float,
    target_2_r: float,
    horizon_days: int,
    unpaid_risks: Iterable[str],
    account: AccountState,
    history: HistoryState,
    settings: config.Settings,
    source: str,
    run_id: str,
    today: date,
    *,
    now: Optional[datetime] = None,
    root: Optional[Path] = None,
    template: Optional[str] = None,
) -> Decision:
    """Run every hard rule, size the trade and return the Decision.

    p_win None means the no-AI baseline: EV and Kelly are skipped (recorded as "ok") and risk per trade is the
    plain max_risk_pct. `now` (default: current UTC time) drives the cool-off; `root` (default: config.ROOT) is
    where the kill-switch file is looked for.
    """
    lim, cst = settings.limits, settings.costs
    root = Path(root) if root is not None else config.ROOT
    now = _aware(now) if now is not None else datetime.now(timezone.utc)
    sym = pack.symbol.upper()
    checks: list[RuleCheck] = []

    def add(name: str, passed: bool, effect: str = "ok", detail: str = "") -> None:
        if not passed and effect == "ok":
            effect = "block"
        checks.append(RuleCheck(name=name, passed=passed, effect=effect, detail=detail))

    def block(name: str, detail: str) -> None:
        add(name, False, "block", detail)

    # kill switch
    kill = root / lim.kill_switch
    if kill.exists():
        block("kill_switch", f"kill switch file {kill} exists: all new trades blocked")
    else:
        add("kill_switch", True, detail=f"no {lim.kill_switch} file in {root}")

    # inputs: fail closed on anything malformed
    problems = []
    judge = judge_label if judge_label in VERDICT_ORDER else "NO-GO"
    if judge_label not in VERDICT_ORDER:
        problems.append(f"unknown judge label {judge_label!r} (treated as NO-GO)")
    h_lo, h_hi = verdict_bounds("horizon_days")
    horizon_ok = isinstance(horizon_days, int) and not isinstance(horizon_days, bool) and h_lo <= horizon_days <= h_hi
    if not horizon_ok:
        problems.append(f"horizon_days {horizon_days!r} outside [{h_lo}, {h_hi}]")
    p_ok = p_win is not None and _finite(p_win) and 0.0 <= p_win <= 1.0
    if p_win is not None and not p_ok:
        problems.append(f"p_win {p_win!r} is not a probability")
    equity, last_equity = account.equity, account.last_equity
    if not (_finite(equity) and equity > 0):
        problems.append(f"equity {equity!r} must be > 0")
    if not (_finite(last_equity) and last_equity > 0):
        problems.append(f"last_equity {last_equity!r} must be > 0")
    if problems:
        block("inputs", "; ".join(problems))
    else:
        add("inputs", True, detail=f"judge {judge_label}, horizon {horizon_days}d, "
                                   f"p_win {'none (baseline)' if p_win is None else f'{p_win:.2f}'}")
    eq = equity if _finite(equity) and equity > 0 else 0.0

    # data age
    age = (today - pack.as_of).days
    if age < 0:
        block("data_age", f"last bar {pack.as_of} is after today {today}")
    elif age > lim.max_data_age_days:
        block("data_age", f"last bar {pack.as_of} is {age} calendar days old (max {lim.max_data_age_days})")
    else:
        add("data_age", True, detail=f"last bar {pack.as_of}, {age} calendar day(s) old (max {lim.max_data_age_days})")

    # daily loss limit
    if _finite(last_equity) and last_equity > 0 and _finite(equity):
        day = (equity - last_equity) / last_equity
        if day <= -lim.max_daily_loss_pct / 100:
            block("daily_loss", f"day P&L {day:+.2%} hit the -{lim.max_daily_loss_pct}% limit")
        else:
            add("daily_loss", True, detail=f"day P&L {day:+.2%} (limit -{lim.max_daily_loss_pct}%)")
    else:
        block("daily_loss", "cannot compute the day's P&L without equity and last_equity")

    # open positions: held positions plus symbols with pending orders (they may fill)
    held = {s.upper() for s, v in account.positions.items() if v}
    pending = {s.upper() for s in account.open_order_symbols}
    n_open = len(held | pending)
    if n_open >= lim.max_open_positions:
        block("open_positions", f"{n_open} positions or pending entries open (max {lim.max_open_positions})")
    else:
        add("open_positions", True, detail=f"{n_open} of {lim.max_open_positions} positions or pending entries used")

    # gross exposure
    gross = sum(abs(v) for v in account.positions.values()) + sum(abs(v) for v in account.open_order_notional.values())
    gross_cap = eq * lim.max_gross_exposure_pct / 100
    headroom = gross_cap - gross
    if headroom <= 0:
        block("gross_exposure", f"gross ${gross:,.0f} (positions + open orders) >= cap ${gross_cap:,.0f}")
    else:
        add("gross_exposure", True, detail=f"gross ${gross:,.0f} of cap ${gross_cap:,.0f}; headroom ${headroom:,.0f}")

    # one position or order per symbol
    if sym in held or sym in pending:
        what = " and ".join(x for x, hit in (("a position", sym in held), ("an open order", sym in pending)) if hit)
        block("symbol_clear", f"already have {what} in {sym}")
    else:
        add("symbol_clear", True, detail=f"no position or open order in {sym}")

    # levels
    atr = pack.metrics.get("atr14")
    levels = None
    try:
        levels = plan_levels(pack.last_close, atr, (stop_atr, target_1_r, target_2_r))
    except ValueError as e:
        block("levels", f"cannot compute levels: {e}")
    if levels:
        entry, stop, t1, t2 = levels
        R = entry - stop
        add("levels", True, detail=f"entry {entry:.2f}, stop {stop:.2f} ({stop_atr} ATR), T1 {t1:.2f} "
                                   f"({target_1_r}R), T2 {t2:.2f} ({target_2_r}R); ATR14 {atr:.2f}")
        rr1 = (t1 - entry) / R
        avg_win = 0.5 * rr1 + 0.5 * (t2 - entry) / R
        # T1 is rounded to the nearest cent, so allow half a cent of rounding below the minimum.
        if rr1 + 0.005 / R + 1e-9 >= lim.min_reward_risk:
            add("reward_risk", True, detail=f"T1 is {rr1:.2f}R (min {lim.min_reward_risk}R)")
        else:
            block("reward_risk", f"T1 is {rr1:.2f}R < min {lim.min_reward_risk}R")
        stop_dist = R / atr
        if stop_dist + 1e-9 >= lim.min_stop_atr:
            add("stop_distance", True, detail=f"stop is {stop_dist:.2f} ATR below entry (min {lim.min_stop_atr})")
        else:
            block("stop_distance", f"stop is {stop_dist:.2f} ATR below entry < min {lim.min_stop_atr}")
        gap_pct = abs(entry - pack.last_close) / pack.last_close * 100
        if gap_pct <= lim.max_entry_gap_pct:
            add("entry_gap", True, detail=f"entry {gap_pct:.2f}% from last close (max {lim.max_entry_gap_pct}%)")
        else:
            block("entry_gap", f"entry {gap_pct:.2f}% from last close > max {lim.max_entry_gap_pct}%")
    else:
        for name in ("reward_risk", "stop_distance", "entry_gap"):
            block(name, "not evaluated: no valid levels")

    # earnings inside the holding window -> unpaid risk
    risks = [str(r).strip() for r in unpaid_risks if str(r).strip()]
    ne = pack.next_earnings
    window_end = today + timedelta(days=(horizon_days if horizon_ok else h_hi) + lim.earnings_buffer_days)
    if ne is not None and today <= ne <= window_end:
        risks.append(f"earnings on {ne.isoformat()}")
        add("earnings", False, "half", f"earnings on {ne} inside {today}..{window_end} (horizon + "
                                       f"{lim.earnings_buffer_days}d buffer): added as an unpaid risk")
    else:
        add("earnings", True, detail=f"next earnings {ne or 'unknown'}, outside {today}..{window_end}")

    risks = list(dict.fromkeys(risks))
    if risks:
        add("unpaid_risks", False, "half", f"unpaid risks: {'; '.join(risks)} -> half size (applied once)")
    else:
        add("unpaid_risks", True, detail="no unpaid risks")

    # cool-off
    streak, last_loss = history.consecutive_losses, history.last_loss_time
    if streak >= lim.cooloff_losses and last_loss is not None:
        since = now - _aware(last_loss)
        if since <= timedelta(hours=lim.cooloff_hours):
            block("cooloff", f"{streak} losses in a row, the last {since.total_seconds() / 3600:.1f}h ago: "
                             f"no new trades for {lim.cooloff_hours}h")
        else:
            add("cooloff", True, detail=f"{streak} losses in a row, but the last was "
                                        f"{since.total_seconds() / 3600:.1f}h ago (> {lim.cooloff_hours}h)")
    elif streak >= lim.cooloff_losses:
        add("cooloff", True, detail=f"{streak} losses in a row but no loss time recorded: cool-off cannot apply")
    else:
        add("cooloff", True, detail=f"loss streak {streak} (cool-off at {lim.cooloff_losses})")

    # calibration, EV and Kelly (AI only)
    risk_frac = lim.max_risk_pct / 100
    p = None
    if p_win is None:
        note = "baseline (p_win is None): no AI probability, skipped"
        add("calibration", True, detail=note)
        add("expected_value", True, detail=note)
        add("kelly", True, detail=f"{note}; risk per trade is the plain {lim.max_risk_pct}% cap")
    elif not p_ok:
        for name in ("calibration", "expected_value", "kelly"):
            block(name, f"invalid p_win {p_win!r}")
        risk_frac = 0.0
    else:
        p = adjusted_p(p_win, history.calibration_scale, lim.p_margin)
        scale = min(1.0, max(0.0, history.calibration_scale))
        add("calibration", True, detail=f"p = clamp({p_win:.3f} x scale {scale:.3f} - margin {lim.p_margin:.3f}) "
                                        f"= {p:.3f} ({history.resolved_calls} resolved calls)")
        if levels:
            c_r = costs_r(entry, stop, cst.fee_bps, cst.slippage_bps)
            ev = expected_value_r(p, avg_win, c_r)
            ev_detail = (f"EV {ev:+.3f}R = {p:.3f} x {avg_win:.3f}R - {1 - p:.3f} x 1R - costs {c_r:.3f}R; "
                         f"avg win = half at T1 + half at T2, {EV_NOTE}")
            if ev > 0:
                add("expected_value", True, detail=ev_detail)
            else:
                block("expected_value", ev_detail)
            k = kelly(p, avg_win)
            if k <= 0:
                block("kelly", f"Kelly {k:.3f} = {p:.3f} - {1 - p:.3f}/{avg_win:.3f} <= 0: no edge to size")
                risk_frac = 0.0
            else:
                kf = lim.kelly_fraction * k
                risk_frac = min(lim.max_risk_pct / 100, kf)
                binds = kf < lim.max_risk_pct / 100
                add("kelly", True, "cap" if binds else "ok",
                    f"{lim.kelly_fraction:g} x Kelly {k:.3f} = {kf:.2%} risk; "
                    + (f"below the {lim.max_risk_pct}% rule, so Kelly caps the risk" if binds
                       else f"above the {lim.max_risk_pct}% rule, which caps it")
                    + f" -> risk {risk_frac:.2%} of equity")
        else:
            block("expected_value", "not evaluated: no valid levels")
            block("kelly", "not evaluated: no valid levels")
            risk_frac = 0.0

    # sizing caps (shares)
    qty = 0
    half = any(c.effect == "half" for c in checks) or judge == "GO SMALLER"
    if levels:
        adv = pack.metrics.get("adv20_usd")
        adv_ok = _finite(adv) and adv > 0
        gap_loss_per_share = R + lim.gap_atr * atr
        caps = {
            "cap_risk": (eq * risk_frac / R,
                         f"risk ${eq * risk_frac:,.2f} ({risk_frac:.2%} of equity) / R {R:.2f}"),
            "cap_position": (eq * lim.max_position_pct / 100 / entry,
                             f"position cap ${eq * lim.max_position_pct / 100:,.0f} "
                             f"({lim.max_position_pct}% of equity) / entry {entry:.2f}"),
            "cap_liquidity": ((adv * lim.max_adv_pct / 100 / entry) if adv_ok else 0.0,
                              f"{lim.max_adv_pct}% of 20d ADV ${adv:,.0f} / entry {entry:.2f}" if adv_ok
                              else "no 20-day average dollar volume (adv20_usd): cannot check liquidity"),
            "cap_gap_stress": (eq * lim.max_gap_loss_pct / 100 / gap_loss_per_share,
                               f"a {lim.gap_atr:g} ATR gap past the stop loses {gap_loss_per_share:.2f}/share; "
                               f"max {lim.max_gap_loss_pct}% of equity = ${eq * lim.max_gap_loss_pct / 100:,.0f}"),
            "cap_exposure": (max(0.0, headroom) / entry,
                             f"gross exposure headroom ${max(0.0, headroom):,.0f} / entry {entry:.2f}"),
        }
        raw = max(0.0, min(v for v, _ in caps.values()))
        binding = min(caps, key=lambda n: caps[n][0])
        for name, (v, d) in caps.items():
            if name == "cap_liquidity" and not adv_ok:
                block(name, d)
            else:
                add(name, True, "cap" if name == binding else "ok", f"{max(0.0, v):,.2f} shares: {d}")
        qty = math.floor(raw)
        full = qty
        if half:
            qty //= 2
        detail = (f"floor(min caps {raw:,.2f}) = {full} ({binding} binds)"
                  + (f", halved once -> {qty}" if half else "")
                  + f"; risk ${qty * R:,.2f}, notional ${qty * entry:,.2f}")
        if qty >= 1:
            add("quantity", True, detail=detail)
        else:
            block("quantity", f"{detail}: less than one share, no trade")
    else:
        for name in CHECK_ORDER[CHECK_ORDER.index("cap_risk"):]:
            block(name, "not evaluated: no valid levels")

    assert [c.name for c in checks] == list(CHECK_ORDER)
    r_label = rules_label(checks)
    final = stricter(judge, r_label)
    notes = [f"judge {judge_label}, rules {r_label}, final {final}", HOLIDAY_NOTE]
    plan = None
    if final != "NO-GO":
        plan = OrderPlan(
            symbol=sym, qty=qty, entry=entry, stop=stop, target_1=t1, target_2=t2,
            risk_usd=round(qty * R, 2), notional=round(qty * entry, 2),
            time_stop=time_stop_date(today, horizon_days), entry_expires=entry_expiry_date(today),
            source=source, run_id=run_id,
        )
    return Decision(run_id=run_id, symbol=sym, as_of=pack.as_of, source=source, final=final, rule_checks=checks,
                    plan=plan, p_win=p_win, template=template, notes=notes)
