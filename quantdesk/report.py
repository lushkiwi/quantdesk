"""Markdown reports for scans and one-off research."""
from __future__ import annotations

from typing import TYPE_CHECKING

from quantdesk.types import Decision

if TYPE_CHECKING:
    from quantdesk.pipeline import Analysis, Desk, ScanResult


def _plan(d: Decision | None) -> str:
    if not d:
        return "n/a"
    if not d.plan:
        return f"**{d.final}**, no order"
    p = d.plan
    return (f"**{d.final}** · buy {p.qty} @ {p.entry:.2f} limit · stop {p.stop:.2f} · T1 {p.target_1:.2f} · "
            f"T2 {p.target_2:.2f} · risk ${p.risk_usd:,.0f} · ${p.notional:,.0f} · exit by {p.time_stop}")


def _checks(d: Decision | None) -> list[str]:
    if not d:
        return []
    out = ["| check | result | detail |", "|---|---|---|"]
    for c in d.rule_checks:
        mark = "ok" if c.passed and c.effect == "ok" else c.effect
        out.append(f"| {c.name} | {mark} | {c.detail.replace('|', '/')} |")
    return out


def _calls_table(calls) -> list[str]:
    if not calls:
        return []
    out = ["| role | backend | model | in | out | USD | billed | s | ok |", "|---|---|---|---|---|---|---|---|---|"]
    for c in calls:
        out.append(f"| {c.role} | {c.backend} | {c.model} | {c.input_tokens:,} | {c.output_tokens:,} | "
                   f"{c.usd:.4f} | {'API' if c.billed else 'plan'} | {c.seconds:.0f} | {'yes' if c.ok else c.error[:60]} |")
    return out


def analysis_section(a: "Analysis", desk: "Desk") -> str:
    lines = [f"## {a.symbol}", "", f"- AI: {_plan(a.ai)}", f"- Baseline (no AI, shadow only): {_plan(a.baseline)}"]
    lines += [f"- {n}" for n in a.notes]
    if a.thesis:
        t = a.thesis
        lines += ["", "### Thesis (" + desk.settings.roles["thesis"].model + ")",
                  f"Direction **{t.direction}**, {t.horizon_days} days, relies on `{t.supporting_template}`.", "",
                  t.thesis, "", f"**Edge:** {t.edge}", "", f"**Other side:** {t.other_side}", "",
                  f"**Invalidation:** {t.invalidation}"]
        if t.key_risks:
            lines += ["", "Key risks:"] + [f"- {r}" for r in t.key_risks]
    if a.critique:
        c = a.critique
        lines += ["", "### Critique (" + desk.settings.roles["critic"].model + ")",
                  f"Suggestion **{c.suggestion}** (confidence {c.confidence:.2f}).", "", c.strongest_bear_case]
        lines += [f"- flaw: {x}" for x in c.flaws] + [f"- data: {x}" for x in c.data_concerns]
        lines += [f"- unpaid risk: {x}" for x in c.unpaid_risks]
    if a.verdict:
        v = a.verdict
        lines += ["", "### Verdict (" + desk.settings.roles["judge"].model + ")",
                  f"**{v.verdict}** · p_win {v.p_win:.2f} · stop {v.stop_atr} ATR · T1 {v.target_1_r} R · "
                  f"T2 {v.target_2_r} R · {v.horizon_days} days · agrees with critic: {v.agree_with_critic}"]
        lines += [f"- {r}" for r in v.reasons] + [f"- unpaid risk: {x}" for x in v.unpaid_risks]
    if a.ai and a.ai.rule_checks:
        lines += ["", "### Hard rules (AI decision)", ""] + _checks(a.ai)
    if a.calls:
        lines += ["", "### Model calls", ""] + _calls_table(a.calls)
    lines += ["", "<details><summary>Evidence given to the models</summary>", "", a.evidence, "", "</details>", ""]
    return "\n".join(lines)


def scan_report(r: "ScanResult", desk: "Desk") -> str:
    acct = r.account
    lines = [f"# Scan {r.today} · run {r.run_id}" + (" · DRY RUN" if r.dry_run else ""), "",
             "Research and paper trading only. Not financial advice.", ""]
    if acct:
        lines.append(f"Account (PAPER): equity ${acct.equity:,.2f}, {len(acct.positions)} positions, "
                     f"open orders in {len(acct.open_order_symbols)} symbols. Orders sent: {'yes' if r.sent else 'no'}.")
    cands = [x for x in r.screened if x.screen.candidate]
    lines += ["", f"Screened {len(r.screened)} symbols; {len(cands)} candidates; {len(r.analyses)} analysed"
              + (f"; over the per-run cap: {', '.join(r.skipped)}" if r.skipped else "") + ".", ""]
    lines += ["| symbol | candidate | best strategy | best deflated Sharpe | AI | baseline |", "|---|---|---|---|---|---|"]
    by_sym = {a.symbol: a for a in r.analyses}
    for x in sorted(r.screened, key=lambda x: (not x.screen.candidate, x.screen.symbol)):
        best = next((b for b in x.screen.results if b.template == x.screen.best), None) or \
            max(x.screen.results, key=lambda b: b.deflated_sharpe)
        a = by_sym.get(x.screen.symbol)
        lines.append(f"| {x.screen.symbol} | {'yes' if x.screen.candidate else ''} | {best.template} | "
                     f"{best.deflated_sharpe:.2f} | {a.ai.final if a and a.ai else ''} | "
                     f"{a.baseline.final if a and a.baseline else ''} |")
    calls = [c for a in r.analyses for c in a.calls]
    if calls:
        api = sum(c.usd for c in calls if c.billed)
        plan = sum(c.usd for c in calls if not c.billed)
        lines += ["", f"Model spend this run: ${api:.4f} on the Gemini API; Claude calls on your plan "
                  f"(notional ${plan:.2f}, not billed)."]
    if r.errors:
        lines += ["", "## Errors", ""] + [f"- {e}" for e in r.errors]
    for a in r.analyses:
        lines += ["", analysis_section(a, desk)]
    return "\n".join(lines) + "\n"
