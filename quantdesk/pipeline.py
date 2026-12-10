"""The desk: screen -> (AI thesis -> critic -> judge) -> hard rules -> PAPER order, plus a no-AI baseline.

`scan` is the daily job. `research` runs the AI on one symbol for a report only (nothing journaled or sent).
`reconcile` syncs orders, cancels stale entries and enforces time stops.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Optional
from zoneinfo import ZoneInfo

import pandas as pd

from quantdesk import config, score
from quantdesk.agents import prompts
from quantdesk.backtest.base_rates import base_rates, render as render_base_rates
from quantdesk.backtest.screen import screen_symbol
from quantdesk.broker.alpaca_paper import AlpacaPaper, BrokerError
from quantdesk.data.alpaca import AlpacaData, AlpacaError
from quantdesk.data.earnings import earnings
from quantdesk.data.edgar import Edgar
from quantdesk.data.pack import build_pack, render_pack
from quantdesk.journal import Journal
from quantdesk.llm.base import LLMError
from quantdesk.llm.ledger import Ledger
from quantdesk.llm.router import LLM
from quantdesk.risk import rules
from quantdesk.strategies.library import TEMPLATES
from quantdesk.types import (AccountState, Critique, DataPack, Decision, HistoryState, LLMCall, ScreenResult,
                             Thesis, Verdict, stricter)

log = logging.getLogger("quantdesk")
NY = ZoneInfo("America/New_York")
HISTORY_START = date(2016, 1, 1)

# The no-AI baseline: same screen, same hard rules, fixed levels, never sent to Alpaca (shadow book only).
BASELINE = dict(stop_atr=2.0, target_1_r=1.5, target_2_r=3.0, horizon_days=28)
# A confident NO-GO from the risk officer caps the judge at half size ("two independent yeses").
CRITIC_VETO_CONFIDENCE = 0.7


def ny_now() -> datetime:
    return datetime.now(NY)


def new_run_id(kind: str) -> str:
    return f"{ny_now():%Y%m%d-%H%M%S}-{kind}"


@dataclass
class Desk:
    settings: config.Settings
    data: AlpacaData
    edgar: Edgar
    journal: Journal
    ledger: Ledger
    broker: Optional[AlpacaPaper]
    _bars: dict = field(default_factory=dict)

    @classmethod
    def open(cls, settings: Optional[config.Settings] = None, broker: bool = True) -> "Desk":
        s = settings or config.load()
        s.data_dir.mkdir(parents=True, exist_ok=True)
        s.reports_dir.mkdir(parents=True, exist_ok=True)
        return cls(settings=s, data=AlpacaData.from_env(s.data_dir / "cache"),
                   edgar=Edgar.from_env(s.data_dir / "cache"), journal=Journal.from_settings(s),
                   ledger=Ledger(s.data_dir / "llm_ledger.jsonl"),
                   broker=AlpacaPaper.from_settings(s) if broker else None)

    def bars(self, symbol: str, start: date = HISTORY_START) -> pd.DataFrame:
        key = (symbol, start)
        if key not in self._bars:
            self._bars[key] = self.data.daily_bars(symbol, start)
        return self._bars[key]

    def bars_fn(self, symbol: str, start: date) -> pd.DataFrame:
        return self.bars(symbol, min(start, HISTORY_START))[lambda d: d.index >= pd.Timestamp(start)]


# ------------------------------------------------------------------ results
@dataclass
class Screened:
    screen: ScreenResult
    bars: pd.DataFrame
    next_earnings: Optional[date]
    earnings_history: list


@dataclass
class Analysis:
    symbol: str
    screened: Screened
    pack: Optional[DataPack] = None
    evidence: str = ""
    thesis: Optional[Thesis] = None
    critique: Optional[Critique] = None
    verdict: Optional[Verdict] = None
    ai: Optional[Decision] = None
    baseline: Optional[Decision] = None
    calls: list[LLMCall] = field(default_factory=list)
    orders: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


@dataclass
class ScanResult:
    run_id: str
    today: date
    screened: list[Screened]
    analyses: list[Analysis]
    skipped: list[str]
    account: Optional[AccountState]
    errors: list[str]
    dry_run: bool
    sent: bool
    report_path: Optional[str] = None


# ------------------------------------------------------------------ steps
def screen_all(desk: Desk, symbols) -> tuple[list[Screened], list[str]]:
    spy = desk.bars(desk.settings.benchmark)
    out, errors = [], []
    for sym in symbols:
        try:
            bars = spy if sym == desk.settings.benchmark else desk.bars(sym)
            nxt, hist = earnings(sym)
            sr = screen_symbol(sym, bars, {"bench": spy, "earnings": hist}, desk.settings)
            out.append(Screened(sr, bars, nxt, hist))
        except Exception as e:                      # one bad symbol must not stop the scan
            errors.append(f"{sym}: screen failed: {type(e).__name__}: {e}")
            log.exception("screen failed for %s", sym)
    return out, errors


def build_evidence(desk: Desk, sc: Screened) -> tuple[DataPack, str]:
    sym, s = sc.screen.symbol, desk.settings
    warnings: list[str] = []
    try:
        news = desk.data.news(sym, days=14, limit=20)
    except AlpacaError as e:
        news, warnings = [], [f"news unavailable: {e}"]
    filings = desk.edgar.recent_filings(sym, days=30)
    insider = desk.edgar.insider_summary(sym, days=90) if desk.edgar.enabled else None
    warnings += list(desk.edgar.warnings)
    spy = desk.bars(s.benchmark)
    pack = build_pack(sym, sc.bars, None if sym == s.benchmark else spy, news=news, filings=filings, insider=insider,
                      next_earnings=sc.next_earnings, earnings_history=sc.earnings_history, benchmark=s.benchmark,
                      warnings=warnings)
    tpl = sc.screen.best or max(sc.screen.results, key=lambda r: r.deflated_sharpe).template
    res = next(r for r in sc.screen.results if r.template == tpl)
    position = TEMPLATES[tpl].signal(sc.bars, res.current_params, {"bench": spy, "earnings": sc.earnings_history})
    rates_md = render_base_rates(base_rates(sc.bars, position, horizon=20), tpl, 20)
    return pack, prompts.evidence(render_pack(pack), sc.screen, rates_md, s)


def baseline_decision(desk: Desk, pack: DataPack, sc: Screened, account: AccountState, history: HistoryState,
                      run_id: str, today: date) -> Decision:
    return rules.evaluate(pack, "GO", None, BASELINE["stop_atr"], BASELINE["target_1_r"], BASELINE["target_2_r"],
                          BASELINE["horizon_days"], [], account, history, desk.settings, "baseline", run_id, today,
                          template=sc.screen.best)


def ai_decision(desk: Desk, llm: LLM, a: Analysis, account: AccountState, history: HistoryState,
                run_id: str, today: date) -> Decision:
    """Thesis -> critic -> judge -> hard rules. Any AI failure is a NO-GO (fail closed)."""
    sym, s = a.symbol, desk.settings

    def no_go(why: str) -> Decision:
        a.notes.append(why)
        return Decision(run_id=run_id, symbol=sym, as_of=a.pack.as_of, source="ai", final="NO-GO",
                        template=a.screened.screen.best, notes=[why])

    try:
        a.thesis, call = llm.ask("thesis", prompts.THESIS_SYSTEM, prompts.thesis_prompt(sym, a.evidence), Thesis)
        a.calls.append(call)
        if a.thesis is None:
            return no_go("dry run: no AI call")
        if a.thesis.direction != "long":
            return no_go("analyst: neutral, no trade")
        a.critique, call = llm.ask("critic", prompts.CRITIC_SYSTEM,
                                   prompts.critic_prompt(sym, a.evidence, a.thesis), Critique)
        a.calls.append(call)
        a.verdict, call = llm.ask("judge", prompts.judge_system(s),
                                  prompts.judge_prompt(sym, a.evidence, a.thesis, a.critique), Verdict)
        a.calls.append(call)
    except LLMError as e:
        a.calls.append(e.call)
        return no_go(f"AI unavailable ({e.kind}): {e}")

    v, c = a.verdict, a.critique
    label = v.verdict
    if c.suggestion == "NO-GO" and c.confidence >= CRITIC_VETO_CONFIDENCE and label == "GO":
        label = "GO SMALLER"
        a.notes.append(f"risk officer said NO-GO with confidence {c.confidence:.2f}: judge capped at GO SMALLER")
    unpaid = list(dict.fromkeys(v.unpaid_risks + c.unpaid_risks))
    template = a.thesis.supporting_template if a.thesis.supporting_template in TEMPLATES else a.screened.screen.best
    d = rules.evaluate(a.pack, label, v.p_win, v.stop_atr, v.target_1_r, v.target_2_r, v.horizon_days, unpaid,
                       account, history, s, "ai", run_id, today, template=template)
    d.notes = a.notes + d.notes
    return d


def send(desk: Desk, a: Analysis, run_id: str) -> None:
    d = a.ai
    if not (d and d.plan and d.final in ("GO", "GO SMALLER") and desk.broker):
        return
    try:
        if not desk.broker.is_tradable(a.symbol):
            a.notes.append("not tradable on Alpaca: no order")
            return
        a.orders = desk.broker.submit(d.plan)
        desk.journal.record_orders(run_id, a.symbol, a.orders)
        a.notes.append(f"sent {len(a.orders)} PAPER bracket order(s)")
    except BrokerError as e:
        a.notes.append(f"order not sent: {e}")
        log.warning("order for %s not sent: %s", a.symbol, e)


# ------------------------------------------------------------------ commands
def scan(desk: Desk, symbols=None, send_orders: Optional[bool] = None, dry_run: bool = False,
         today: Optional[date] = None) -> ScanResult:
    s = desk.settings
    today = today or ny_now().date()
    run_id = new_run_id("scan")
    do_send = (s.allow_send if send_orders is None else send_orders) and not dry_run
    if not dry_run:
        desk.journal.start_run(run_id, "scan", {"send": do_send})
    errors: list[str] = []
    screened, errs = screen_all(desk, symbols or s.universe)
    errors += errs
    candidates = sorted((x for x in screened if x.screen.candidate),
                        key=lambda x: -max(r.deflated_sharpe for r in x.screen.results))
    chosen = candidates[: s.budget.max_ai_candidates_per_run]
    skipped = [x.screen.symbol for x in candidates[s.budget.max_ai_candidates_per_run:]]

    account = None
    history = HistoryState()
    if desk.broker:
        try:
            sync_orders(desk)
            account = desk.broker.account_state()
        except BrokerError as e:
            errors.append(f"Alpaca account unavailable: {e}")
    history = score.history_state(desk.journal, desk.bars_fn, s.costs)
    llm = LLM(s, desk.ledger, run_id, dry_run=dry_run)

    analyses = []
    for sc in chosen:
        a = Analysis(sc.screen.symbol, sc)
        try:
            a.pack, a.evidence = build_evidence(desk, sc)
        except Exception as e:
            errors.append(f"{a.symbol}: evidence failed: {type(e).__name__}: {e}")
            log.exception("evidence failed for %s", a.symbol)
            continue
        acct = account or AccountState(equity=0.0, last_equity=0.0)   # equity 0 -> rules fail closed
        a.baseline = baseline_decision(desk, a.pack, sc, acct, history, run_id, today)
        a.ai = ai_decision(desk, llm, a, acct, history, run_id, today)
        if not dry_run:
            desk.journal.record_decision(a.baseline)
            desk.journal.record_decision(a.ai)
        if do_send:
            send(desk, a, run_id)
            if a.orders and desk.broker:
                account = desk.broker.account_state()          # new open orders count against the caps
        analyses.append(a)

    result = ScanResult(run_id, today, screened, analyses, skipped, account, errors, dry_run, do_send)
    from quantdesk.report import scan_report
    path = s.reports_dir / f"{run_id}{'-dryrun' if dry_run else ''}.md"
    path.write_text(scan_report(result, desk), encoding="utf-8")
    result.report_path = str(path)
    if not dry_run:
        desk.journal.finish_run(run_id, "ok" if not errors else "errors",
                                {"candidates": len(candidates), "analysed": len(analyses), "errors": errors[:20],
                                 "report": str(path)})
    return result


def research(desk: Desk, symbol: str) -> tuple[Analysis, str]:
    """Full AI analysis of one symbol whether or not it is a candidate. Report only: nothing journaled or sent."""
    s = desk.settings
    run_id = new_run_id("research")
    today = ny_now().date()
    screened, errs = screen_all(desk, [symbol.upper()])
    if not screened:
        raise RuntimeError("; ".join(errs) or f"{symbol}: no data")
    sc = screened[0]
    a = Analysis(sc.screen.symbol, sc)
    a.pack, a.evidence = build_evidence(desk, sc)
    account = desk.broker.account_state() if desk.broker else AccountState(equity=0.0, last_equity=0.0)
    history = score.history_state(desk.journal, desk.bars_fn, s.costs)
    a.baseline = baseline_decision(desk, a.pack, sc, account, history, run_id, today)
    a.ai = ai_decision(desk, LLM(s, desk.ledger, run_id), a, account, history, run_id, today)
    from quantdesk.report import analysis_section
    md = (f"# Research {a.symbol} · {today}\n\nOne-off research: not journaled, no order sent.\n"
          f"Screen candidate: {'yes' if sc.screen.candidate else 'no'}.\n\n" + analysis_section(a, desk))
    path = s.reports_dir / f"{run_id}-{a.symbol}.md"
    path.write_text(md, encoding="utf-8")
    return a, str(path)


def sync_orders(desk: Desk) -> int:
    """Refresh journaled orders from Alpaca (status, fills)."""
    plans = desk.journal.open_plans("ai")
    if not plans or not desk.broker:
        return 0
    n = 0
    for p in plans:
        for o in desk.journal.orders_for(p.run_id, p.symbol):
            if o.get("parent_id"):
                continue
            fresh = desk.broker.get_order(o["alpaca_id"])
            if fresh:
                n += desk.journal.update_orders([fresh])
    return n


def reconcile(desk: Desk, today: Optional[date] = None) -> list[dict]:
    today = today or ny_now().date()
    run_id = new_run_id("reconcile")
    desk.journal.start_run(run_id, "reconcile")
    actions: list[dict] = []
    try:
        actions.append({"action": "synced", "orders": sync_orders(desk)})
        plans = desk.journal.open_plans("ai")
        actions += desk.broker.cancel_expired_entries(today, plans)
        actions += desk.broker.close_time_stopped(today, plans)
        sync_orders(desk)
        for act in actions:
            if act.get("action") in ("closed_position", "no_position", "cancelled_entry") and act.get("run_id"):
                desk.journal.close_plan(act["run_id"], act["symbol"], "ai", act["action"])
        desk.journal.finish_run(run_id, "ok", {"actions": actions[:50]})
    except Exception as e:
        desk.journal.finish_run(run_id, "errors", {"error": f"{type(e).__name__}: {e}", "actions": actions[:50]})
        raise
    return actions
