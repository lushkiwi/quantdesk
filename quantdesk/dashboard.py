"""One-page HTML dashboard (data/dashboard.html): account, positions, open orders, every decision with the model
reasoning, the AI-vs-baseline scorecard, model spend and the schedule's recent activity.

`collect` gathers state (each source fails on its own and is listed under "Problems"); `render` is pure. The model
reasoning comes from the scan reports (reports/<run_id>.md), split per analysed symbol. Everything that reaches the
page is HTML-escaped, including model text and news headlines; the page loads nothing from the network.
"""
from __future__ import annotations

import html
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from quantdesk.types import Decision

LOG_NOISE = ("SEC_USER_AGENT is empty", "No earnings dates found")
REFRESH_SECONDS = 300


# ------------------------------------------------------------------ markdown (the subset our reports use)
def _inline(s: str) -> str:
    s = html.escape(s, quote=False)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    return re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def md_to_html(md: str, shift: int = 1) -> str:
    """Headings (shifted down `shift` levels), bullets, pipe tables, bold, code, paragraphs, and the report's own
    `<details><summary>...</summary>` / `</details>` lines. All other text is escaped."""
    out: list[str] = []
    lines = md.splitlines()
    i, para, in_list = 0, [], False

    def flush():
        nonlocal para, in_list
        if para:
            out.append("<p>" + " ".join(_inline(p) for p in para) + "</p>")
            para = []
        if in_list:
            out.append("</ul>")
            in_list = False

    while i < len(lines):
        line = lines[i]
        s = line.strip()
        m = re.fullmatch(r"<details><summary>(.*)</summary>", s)
        if m:
            flush()
            out.append(f"<details class='evidence'><summary>{html.escape(m.group(1))}</summary>")
        elif s == "</details>":
            flush()
            out.append("</details>")
        elif not s:
            flush()
        elif m := re.match(r"(#{1,6})\s+(.*)", s):
            flush()
            n = min(6, len(m.group(1)) + shift)
            out.append(f"<h{n}>{_inline(m.group(2))}</h{n}>")
        elif s.startswith("|") and i + 1 < len(lines) and re.fullmatch(r"\|?[\s:|-]+\|?", lines[i + 1].strip()):
            flush()
            head = _cells(s)
            rows = []
            i += 2
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(_cells(lines[i]))
                i += 1
            out.append("<div class='tbl'><table><thead><tr>" + "".join(f"<th>{_inline(h)}</th>" for h in head)
                       + "</tr></thead><tbody>" + "".join(
                           "<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in r) + "</tr>" for r in rows)
                       + "</tbody></table></div>")
            continue
        elif s.startswith("- "):
            if para:
                out.append("<p>" + " ".join(_inline(p) for p in para) + "</p>")
                para = []
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{_inline(s[2:])}</li>")
        else:
            if in_list:
                out.append("</ul>")
                in_list = False
            para.append(s)
        i += 1
    flush()
    return "\n".join(out)


def report_sections(text: str, symbols) -> dict[str, str]:
    """Split a scan report into {symbol: markdown of its analysis section} for the analysed `symbols`.
    A section runs from its `## SYM` line to the next analysed symbol's heading (evidence sub-headings included)."""
    want = set(symbols)
    lines = text.splitlines()
    starts = [(i, l[3:].strip()) for i, l in enumerate(lines) if l.startswith("## ") and l[3:].strip() in want]
    out = {}
    for k, (i, sym) in enumerate(starts):
        end = starts[k + 1][0] if k + 1 < len(starts) else len(lines)
        out[sym] = "\n".join(lines[i + 1:end]).strip()
    return out


def report_screen_table(text: str) -> str:
    """The screen summary table at the top of a scan report (markdown), or ''."""
    lines = text.splitlines()
    for i, l in enumerate(lines):
        if l.startswith("| symbol | candidate |"):
            j = i
            while j < len(lines) and lines[j].startswith("|"):
                j += 1
            return "\n".join(lines[i:j])
    return ""


# ------------------------------------------------------------------ state
@dataclass
class State:
    now: datetime
    heartbeat: str = ""
    kill_switch: bool = False
    schedule_installed: bool = False
    clock: dict = field(default_factory=dict)
    account: dict = field(default_factory=dict)
    positions: list[dict] = field(default_factory=list)
    open_orders: list[dict] = field(default_factory=list)
    decisions: list[Decision] = field(default_factory=list)
    outcomes: dict = field(default_factory=dict)          # (run_id, symbol, source) -> Outcome
    plan_states: dict = field(default_factory=dict)       # (run_id, symbol, source) -> (state, closed_reason)
    orders: dict = field(default_factory=dict)            # (run_id, symbol) -> [journal order rows]
    runs: list[dict] = field(default_factory=list)
    reasoning: dict = field(default_factory=dict)         # (run_id, symbol) -> markdown
    screen_tables: dict = field(default_factory=dict)     # run_id -> markdown table
    benchmark: str = "SPY"
    benchmark_return: Optional[tuple] = None
    spend: dict = field(default_factory=dict)
    log_lines: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)


def _tail(path: Path, n: int = 40) -> list[str]:
    if not path.exists():
        return []
    lines = [l for l in path.read_text(encoding="utf-8", errors="replace").splitlines()
             if l.strip() and not any(x in l for x in LOG_NOISE)]
    return lines[-n:]


def collect(desk, now: Optional[datetime] = None) -> State:
    from quantdesk import config, score
    from quantdesk.pipeline import ny_now
    s = desk.settings
    st = State(now=now or ny_now(), benchmark=s.benchmark)
    hb = s.data_dir / "last_auto.txt"
    st.heartbeat = hb.read_text().strip() if hb.exists() else ""
    st.kill_switch = (config.ROOT / s.limits.kill_switch).exists()
    st.schedule_installed = (Path.home() / "Library" / "LaunchAgents" / "com.quantdesk.auto.plist").exists()

    if desk.broker:
        try:
            st.clock = desk.broker.clock()
            st.account = desk.broker.account()
            st.positions = desk.broker.positions()
            st.open_orders = desk.broker.open_orders(nested=True)
        except Exception as e:
            st.problems.append(f"Alpaca: {type(e).__name__}: {e}")

    j = desk.journal
    st.decisions = j.decisions()
    st.runs = j.runs()
    for r in j.db.execute("SELECT run_id, symbol, source, plan_state, closed_reason FROM decisions"):
        st.plan_states[(r["run_id"], r["symbol"], r["source"])] = (r["plan_state"], r["closed_reason"])
    for d in st.decisions:
        if d.source == "ai" and (d.run_id, d.symbol) not in st.orders:
            st.orders[(d.run_id, d.symbol)] = j.orders_for(d.run_id, d.symbol)

    try:
        for d, o in score.outcomes(j, desk.bars_fn, s.costs):
            st.outcomes[(d.run_id, d.symbol, d.source)] = o
        if st.decisions:
            st.benchmark_return = score.benchmark_return(desk.bars_fn, s.benchmark,
                                                         min(d.as_of for d in st.decisions))
    except Exception as e:
        st.problems.append(f"shadow book: {type(e).__name__}: {e}")

    by_run: dict[str, set] = {}
    for d in st.decisions:
        by_run.setdefault(d.run_id, set()).add(d.symbol)
    for r in st.runs:
        rp = r["notes"].get("report") if isinstance(r.get("notes"), dict) else None
        path = Path(rp) if rp else s.reports_dir / f"{r['run_id']}.md"
        if r["kind"] != "scan" or not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        st.screen_tables[r["run_id"]] = report_screen_table(text)
        for sym, md in report_sections(text, by_run.get(r["run_id"], ())).items():
            st.reasoning[(r["run_id"], sym)] = md

    from quantdesk.llm.ledger import start_of_today
    rows = list(desk.ledger.rows())
    today0 = start_of_today()
    by_role: dict[str, dict] = {}
    for x in rows:
        k = f"{x.get('role')} · {x.get('model')}"
        b = by_role.setdefault(k, {"calls": 0, "usd": 0.0, "billed": bool(x.get("billed")), "in": 0, "out": 0})
        b["calls"] += 1
        b["usd"] += float(x.get("usd") or 0)
        b["in"] += int(x.get("input_tokens") or 0)
        b["out"] += int(x.get("output_tokens") or 0)
    st.spend = {"today": desk.ledger.spent_usd(since=today0), "all": desk.ledger.spent_usd(),
                "cap_day": s.budget.max_usd_per_day, "cap_run": s.budget.max_usd_per_run, "by_role": by_role}
    st.log_lines = _tail(s.data_dir / "logs" / "auto.log")
    return st


# ------------------------------------------------------------------ render helpers
def e(x: Any) -> str:
    return html.escape("" if x is None else str(x))


def money(x, sign: bool = False) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "–"
    return f"{'+' if sign and v > 0 else '-' if v < 0 else ''}${abs(v):,.2f}"


def _num(x) -> Optional[float]:
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def badge(label: Optional[str]) -> str:
    if not label:
        return "<span class='badge muted'>–</span>"
    cls = {"GO": "go", "GO SMALLER": "half", "NO-GO": "no", "win": "go", "loss": "no", "open": "half",
           "unfilled": "muted", "time_stop": "muted", "filled": "go", "canceled": "muted", "new": "half",
           "accepted": "half", "held": "muted"}.get(label, "muted")
    return f"<span class='badge {cls}'>{e(label)}</span>"


def ladder(stop: float, entry: float, t1: float, t2: float, px: Optional[float]) -> str:
    """Horizontal price ladder stop -> entry -> T1 -> T2 with the current price marked."""
    lo, hi = stop, t2
    span = hi - lo or 1.0

    def pos(v):
        return max(0.0, min(100.0, (v - lo) / span * 100))

    marks = "".join(f"<div class='tick' style='left:{pos(v):.1f}%'><span>{lab}<br>{v:,.2f}</span></div>"
                    for lab, v in (("stop", stop), ("entry", entry), ("T1", t1), ("T2", t2)))
    now = ""
    if px is not None:
        cls = "up" if px >= entry else "down"
        now = f"<div class='now {cls}' style='left:{pos(px):.1f}%' title='now {px:,.2f}'></div>"
    return (f"<div class='ladder'><div class='seg loss' style='left:0;width:{pos(entry):.1f}%'></div>"
            f"<div class='seg gain' style='left:{pos(entry):.1f}%;width:{100 - pos(entry):.1f}%'></div>"
            f"{marks}{now}</div>")


def _plan_line(d: Decision) -> str:
    p = d.plan
    if not p:
        return "no order"
    return (f"{p.qty} @ {p.entry:,.2f} · stop {p.stop:,.2f} · T1 {p.target_1:,.2f} · T2 {p.target_2:,.2f} · "
            f"risk {money(p.risk_usd)} · exit by {p.time_stop}")


def _outcome_cell(o) -> str:
    if o is None:
        return badge(None)
    extra = f" {o.r_multiple:+.2f}R" if o.r_multiple is not None else ""
    fill = f" · fill {o.fill_price:,.2f} {o.entry_date}" if o.fill_price else ""
    return f"{badge(o.status)}<span class='sub'>{e(extra + fill)}</span>"


# ------------------------------------------------------------------ sections
def _header(st: State) -> str:
    c = st.clock
    market = ("open" if c.get("is_open") else "closed") if c else "unknown"
    nxt = c.get("next_close") if c.get("is_open") else c.get("next_open")
    pills = [
        f"<span class='pill {'ok' if market == 'open' else ''}'>market {e(market)}"
        + (f" · next {'close' if c.get('is_open') else 'open'} {e(str(nxt)[:16].replace('T', ' '))}" if nxt else "")
        + "</span>",
        f"<span class='pill {'ok' if st.schedule_installed else 'bad'}'>schedule "
        f"{'on' if st.schedule_installed else 'off'}{' · last tick ' + e(st.heartbeat) if st.heartbeat else ''}</span>",
        f"<span class='pill {'bad' if st.kill_switch else 'ok'}'>kill switch {'ON' if st.kill_switch else 'off'}</span>",
    ]
    return (f"<header><div><h1>quantdesk</h1><p class='sub'>PAPER account · updated {st.now:%a %b %d, %H:%M} ET · "
            f"reloads every {REFRESH_SECONDS // 60} min</p></div><div class='pills'>{''.join(pills)}</div></header>")


def _kpis(st: State) -> str:
    a = st.account
    eq, last = _num(a.get("equity")), _num(a.get("last_equity"))
    day = (eq - last) if eq is not None and last is not None else None
    upl = sum(_num(p.get("unrealized_pl")) or 0 for p in st.positions)
    invested = sum(_num(p.get("market_value")) or 0 for p in st.positions)
    ai = [o for (r, s, src), o in st.outcomes.items() if src == "ai" and o.resolved]
    total_r = sum(o.r_multiple or 0 for o in ai)

    def tile(label, value, sub="", cls=""):
        return (f"<div class='tile'><div class='label'>{e(label)}</div><div class='value {cls}'>{value}</div>"
                f"<div class='sub'>{sub}</div></div>")

    pc = lambda v: "pos" if (v or 0) > 0 else "neg" if (v or 0) < 0 else ""  # noqa: E731
    return "<section class='tiles'>" + "".join([
        tile("Equity", money(eq), f"cash {money(a.get('cash'))}"),
        tile("Today", money(day, True), f"{(day / last * 100):+.2f}% vs last close" if day is not None and last else "",
             pc(day)),
        tile("Open P/L", money(upl, True), f"{len(st.positions)} position(s) · {money(invested)} invested", pc(upl)),
        tile("AI resolved", f"{len(ai)}", f"total {total_r:+.2f}R" if ai else "no closed trades yet"),
        tile("Gemini spend", money(st.spend.get("today")),
             f"today of {money(st.spend.get('cap_day'))} cap · all time {money(st.spend.get('all'))}"),
    ]) + "</section>"


def _positions(st: State) -> str:
    plans = {d.symbol: d for d in st.decisions
             if d.source == "ai" and d.plan and st.plan_states.get((d.run_id, d.symbol, "ai"), (None,))[0] == "open"}
    rows = []
    for p in st.positions:
        sym = p["symbol"]
        px, avg = _num(p.get("current_price")), _num(p.get("avg_entry_price"))
        d = plans.get(sym)
        lad = ""
        if d and d.plan:
            pl = d.plan
            r = (px - avg) / (avg - pl.stop) if px and avg and avg > pl.stop else None
            lad = (ladder(pl.stop, avg or pl.entry, pl.target_1, pl.target_2, px)
                   + f"<div class='sub'>{'%+.2fR now · ' % r if r is not None else ''}time stop {pl.time_stop}"
                   f" · run {e(d.run_id)}</div>")
        upl = _num(p.get("unrealized_pl"))
        rows.append(
            f"<div class='position'><div class='posrow'><div><strong class='sym'>{e(sym)}</strong> "
            f"<span class='sub'>{e(p.get('qty'))} sh @ {money(avg)}</span></div>"
            f"<div>now <strong>{money(px)}</strong> · <span class='{'pos' if (upl or 0) >= 0 else 'neg'}'>"
            f"{money(upl, True)} ({(_num(p.get('unrealized_plpc')) or 0) * 100:+.2f}%)</span></div></div>{lad}</div>")
    if not rows:
        rows.append("<p class='empty'>No open positions.</p>")
    orders = []
    for o in st.open_orders:
        legs = ", ".join(f"{l.get('type')} {l.get('limit_price') or l.get('stop_price')} ({l.get('status')})"
                         for l in o.get("legs") or [])
        orders.append(f"<tr><td>{e(o.get('symbol'))}</td><td>{e(o.get('side'))} {e(o.get('qty'))}</td>"
                      f"<td>{e(o.get('type'))} {e(o.get('limit_price') or o.get('stop_price') or '')}</td>"
                      f"<td>{badge(o.get('status'))}</td><td class='sub'>{e(legs)}</td>"
                      f"<td class='sub'>{e(str(o.get('submitted_at') or '')[:16].replace('T', ' '))} UTC</td></tr>")
    otbl = ("<div class='tbl'><table><thead><tr><th>symbol</th><th>side</th><th>order</th><th>status</th>"
            "<th>legs</th><th>submitted</th></tr></thead><tbody>" + "".join(orders) + "</tbody></table></div>"
            if orders else "<p class='empty'>No open orders.</p>")
    return (f"<section><h2>Positions</h2>{''.join(rows)}<h3>Open orders at Alpaca</h3>{otbl}"
            "<p class='note'>Bracket exits that are armed but waiting show as <em>held</em> (stop) or <em>new</em> "
            "(take profit).</p></section>")


def _scorecard(st: State) -> str:
    rows = []
    for src in ("ai", "baseline"):
        ds = [d for d in st.decisions if d.source == src and d.final in ("GO", "GO SMALLER") and d.plan]
        os_ = [st.outcomes.get((d.run_id, d.symbol, src)) for d in ds]
        filled = sum(1 for o in os_ if o and o.entry_date)
        res = [o for o in os_ if o and o.resolved]
        wins = sum(o.status == "win" for o in res)
        tot = sum(o.r_multiple or 0 for o in res)
        rows.append(f"<tr><td><strong>{'AI' if src == 'ai' else 'Baseline (no AI)'}</strong></td><td>{len(ds)}</td>"
                    f"<td>{filled}</td><td>{len(res)}</td><td>{f'{wins / len(res):.0%}' if res else '–'}</td>"
                    f"<td>{f'{tot / len(res):+.2f}' if res else '–'}</td><td>{f'{tot:+.2f}' if res else '–'}</td></tr>")
    b = st.benchmark_return
    bench = (f"{e(st.benchmark)} buy and hold from {b[1]} to {b[2]}: <strong>{b[0]:+.2%}</strong>" if b else "")
    return ("<section><h2>Scorecard: does the AI add value?</h2><div class='tbl'><table><thead><tr><th>source</th>"
            "<th>GO calls</th><th>filled</th><th>resolved</th><th>win rate</th><th>mean R</th><th>total R</th></tr>"
            "</thead><tbody>" + "".join(rows) + "</tbody></table></div>"
            f"<p class='note'>Both are scored on the shadow book (simulated from daily bars, net of costs), so the "
            f"comparison is like for like. Win = Target 1 before the stop. {bench}</p></section>")


def _decisions(st: State) -> str:
    by_run: dict[str, dict[str, dict[str, Decision]]] = {}
    for d in st.decisions:
        by_run.setdefault(d.run_id, {}).setdefault(d.symbol, {})[d.source] = d
    if not by_run:
        return "<section><h2>Decisions</h2><p class='empty'>No decisions yet.</p></section>"
    runs = {r["run_id"]: r for r in st.runs}
    out = ["<section><h2>Decisions and model reasoning</h2>"]
    for k, run_id in enumerate(sorted(by_run, reverse=True)):
        syms = by_run[run_id]
        notes = runs.get(run_id, {}).get("notes", {})
        head = (f"<h3>{e(run_id)} <span class='sub'>· {notes.get('candidates', len(syms))} candidates · "
                f"{len(syms)} analysed</span></h3>")
        out.append(f"<div class='run'>{head}")
        order = sorted(syms, key=lambda s: ({"GO": 0, "GO SMALLER": 1}.get(
            (syms[s].get("ai").final if syms[s].get("ai") else ""), 2), s))
        for sym in order:
            ai, bl = syms[sym].get("ai"), syms[sym].get("baseline")
            o_ai = st.outcomes.get((run_id, sym, "ai"))
            o_bl = st.outcomes.get((run_id, sym, "baseline"))
            brokers = st.orders.get((run_id, sym), [])
            entries = [o for o in brokers if o.get("leg") == "entry"]
            broker_txt = ", ".join(
                f"{o.get('status')}" + (f" {o['filled_qty']:g} @ {o['filled_avg_price']:,.2f}"
                                        if o.get("filled_avg_price") else "") for o in entries)
            md = st.reasoning.get((run_id, sym))
            reason = _reasoning_html(md) if md else "<p class='note'>No report section found for this decision.</p>"
            ai_notes = "".join(f"<li>{e(n)}</li>" for n in (ai.notes if ai else []))
            out.append(
                f"<article class='card'><div class='cardhead'><strong class='sym'>{e(sym)}</strong>"
                f"<span class='sub'>{e(ai.template if ai else (bl.template if bl else ''))}"
                f"{' · p_win %.2f' % ai.p_win if ai and ai.p_win is not None else ''}</span></div>"
                f"<div class='grid2'>"
                f"<div><div class='label'>AI</div>{badge(ai.final if ai else None)} "
                f"<span class='sub'>{e(_plan_line(ai)) if ai else ''}</span>"
                f"<div class='sub'>Alpaca: {e(broker_txt) or 'no order'} · shadow: </div>{_outcome_cell(o_ai)}"
                f"{f'<ul class=notes>{ai_notes}</ul>' if ai_notes else ''}</div>"
                f"<div><div class='label'>Baseline (shadow only)</div>{badge(bl.final if bl else None)} "
                f"<span class='sub'>{e(_plan_line(bl)) if bl else ''}</span>"
                f"<div class='sub'>shadow: </div>{_outcome_cell(o_bl)}</div></div>{reason}</article>")
        tbl = st.screen_tables.get(run_id)
        if tbl:
            out.append(f"<details class='screen'><summary>Full screen ({e(run_id)})</summary>"
                       f"{md_to_html(tbl)}</details>")
        out.append("</div>")
    out.append("</section>")
    return "".join(out)


def reasoning_parts(md: str) -> list[tuple[str, str]]:
    """Split one symbol's report section into (title, markdown) parts: Thesis, Critique, Verdict, Hard rules,
    Model calls and Evidence. The summary bullets before the first `###` duplicate the card and are dropped."""
    parts: list[tuple[str, str]] = []
    title, buf = None, []
    for line in md.splitlines():
        if line.startswith("### "):
            if title:
                parts.append((title, "\n".join(buf).strip()))
            title, buf = line[4:].strip(), []
        elif line.strip().startswith("<details><summary>Evidence"):
            if title:
                parts.append((title, "\n".join(buf).strip()))
            title, buf = "Evidence given to the models", []
        elif line.strip() == "</details>" and title == "Evidence given to the models":
            continue
        elif title:
            buf.append(line)
    if title:
        parts.append((title, "\n".join(buf).strip()))
    return parts


def _reasoning_html(md: str) -> str:
    parts = reasoning_parts(md)
    if not parts:
        return ""
    model_parts = [t for t, _ in parts if t.split(" ")[0] in ("Thesis", "Critique", "Verdict")]
    open_title = model_parts[-1] if model_parts else None     # the last word the models had
    return "<div class='why'>" + "".join(
        f"<details{' open' if t == open_title else ''}><summary>{e(t)}</summary><div class='md'>"
        f"{md_to_html(body, shift=3)}</div></details>" for t, body in parts) + "</div>"


def _spend(st: State) -> str:
    rows = "".join(
        f"<tr><td>{e(k)}</td><td>{v['calls']}</td><td>{v['in']:,}</td><td>{v['out']:,}</td>"
        f"<td>{money(v['usd'])}</td><td>{'API (real money)' if v['billed'] else 'Claude plan (notional)'}</td></tr>"
        for k, v in sorted(st.spend.get("by_role", {}).items()))
    return ("<section><h2>Model calls</h2><div class='tbl'><table><thead><tr><th>role · model</th><th>calls</th>"
            "<th>tokens in</th><th>tokens out</th><th>USD</th><th>billed to</th></tr></thead><tbody>" + rows +
            f"</tbody></table></div><p class='note'>Caps: {money(st.spend.get('cap_run'))} per run, "
            f"{money(st.spend.get('cap_day'))} per day (Gemini API only).</p></section>")


def _activity(st: State) -> str:
    runs = "".join(
        f"<tr><td>{e(r['run_id'])}</td><td>{e(r['kind'])}</td><td>{badge('filled' if r['status'] == 'ok' else r['status'])}"
        f"</td><td class='sub'>{e(_run_summary(r))}</td></tr>"
        for r in reversed(st.runs[-15:]))
    log = "\n".join(st.log_lines)
    return ("<section><h2>Schedule activity</h2><div class='tbl'><table><thead><tr><th>run</th><th>kind</th>"
            "<th>status</th><th>summary</th></tr></thead><tbody>" + runs + "</tbody></table></div>"
            f"<details><summary>auto.log (last {len(st.log_lines)} lines, known noise hidden)</summary>"
            f"<pre>{e(log)}</pre></details></section>")


def _run_summary(r: dict) -> str:
    n = r.get("notes") or {}
    if r["kind"] == "scan":
        if n.get("skipped"):
            return f"skipped: {n['skipped']}"
        return f"{n.get('candidates', '?')} candidates, {n.get('analysed', '?')} analysed" + (
            f", {len(n['errors'])} errors" if n.get("errors") else "")
    acts = [a for a in n.get("actions", []) if a.get("action") != "synced"]
    if n.get("error"):
        return n["error"]
    return ", ".join(f"{a.get('action')} {a.get('symbol', '')}".strip() for a in acts) or "nothing to do"


CSS = """
:root{--bg:#f6f7f9;--card:#fff;--ink:#16191d;--sub:#5d6670;--line:#e3e6ea;--go:#137a3f;--go-bg:#e3f4ea;
--half:#8a5a00;--half-bg:#fdf1d8;--no:#b42318;--no-bg:#fde7e5;--muted-bg:#eef0f3;--accent:#2f5bd3}
@media (prefers-color-scheme:dark){:root{--bg:#0f1114;--card:#171a1f;--ink:#e7eaee;--sub:#97a1ac;--line:#2a2f36;
--go:#5fd08f;--go-bg:#10291b;--half:#f0bf5a;--half-bg:#2e2410;--no:#ff8a80;--no-bg:#341614;--muted-bg:#22262c;--accent:#8aa8ff}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 -apple-system,
BlinkMacSystemFont,"Segoe UI",Inter,sans-serif}main{max-width:1100px;margin:0 auto;padding:20px 16px 60px}
header{display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;align-items:flex-end;margin-bottom:16px}
h1{margin:0;font-size:22px}h2{font-size:16px;margin:0 0 12px}h3{font-size:14px;margin:18px 0 8px}
h4,h5,h6{font-size:13px;margin:14px 0 6px}section{background:var(--card);border:1px solid var(--line);
border-radius:12px;padding:16px;margin-bottom:16px}.sub{color:var(--sub);font-size:12.5px}
.pills{display:flex;gap:6px;flex-wrap:wrap}.pill{border:1px solid var(--line);border-radius:99px;padding:3px 10px;
font-size:12px;color:var(--sub);background:var(--card)}.pill.ok{color:var(--go)}.pill.bad{color:var(--no);
border-color:var(--no)}.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px;
background:none;border:0;padding:0}.tile{background:var(--card);border:1px solid var(--line);border-radius:12px;
padding:12px 14px}.label{font-size:11.5px;text-transform:uppercase;letter-spacing:.04em;color:var(--sub)}
.value{font-size:22px;font-weight:600;font-variant-numeric:tabular-nums}.pos{color:var(--go)}.neg{color:var(--no)}
.badge{display:inline-block;border-radius:6px;padding:1px 7px;font-size:12px;font-weight:600;background:var(--muted-bg);
color:var(--sub)}.badge.go{background:var(--go-bg);color:var(--go)}.badge.half{background:var(--half-bg);
color:var(--half)}.badge.no{background:var(--no-bg);color:var(--no)}.sym{font-size:16px}
.position+.position{border-top:1px solid var(--line);padding-top:10px}.posrow{display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px}
.ladder{position:relative;height:8px;border-radius:4px;margin:34px 8px 30px;background:var(--muted-bg)}
.seg{position:absolute;top:0;height:8px}.seg.loss{background:var(--no-bg);border-radius:4px 0 0 4px}
.seg.gain{background:var(--go-bg);border-radius:0 4px 4px 0}.tick{position:absolute;top:-4px;width:1px;height:16px;
background:var(--sub)}.tick span{position:absolute;top:18px;left:50%;transform:translateX(-50%);font-size:11px;
color:var(--sub);white-space:nowrap;text-align:center;line-height:1.2}.now{position:absolute;top:-7px;width:14px;
height:22px;margin-left:-7px;border-radius:4px;border:2px solid var(--card)}.now.up{background:var(--go)}
.now.down{background:var(--no)}.tbl{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:13px;
font-variant-numeric:tabular-nums}th,td{text-align:left;padding:5px 8px;border-bottom:1px solid var(--line);
vertical-align:top}th{color:var(--sub);font-weight:500;font-size:12px}.card{border:1px solid var(--line);
border-radius:10px;padding:12px 14px;margin:10px 0}.cardhead{display:flex;gap:10px;align-items:baseline;
margin-bottom:8px}.grid2{display:grid;grid-template-columns:1fr 1fr;gap:16px}@media (max-width:720px){
.grid2{grid-template-columns:1fr}}details{margin-top:8px}.why{margin-top:10px;border-top:1px solid var(--line);padding-top:4px}summary{cursor:pointer;color:var(--accent);
font-size:13px}.md{border-left:3px solid var(--line);padding-left:12px;margin-top:8px}.md p,.md li{max-width:80ch}
.md ul{padding-left:18px}details.evidence{background:var(--bg);border-radius:8px;padding:8px 12px}
ul.notes{margin:6px 0 0;padding-left:18px;color:var(--sub);font-size:12.5px}.note{color:var(--sub);font-size:12.5px}
.empty{color:var(--sub)}pre{white-space:pre-wrap;font-size:12px;background:var(--bg);padding:10px;border-radius:8px;
max-height:360px;overflow:auto}code{font-size:12px;background:var(--muted-bg);padding:0 4px;border-radius:4px}
.problems{border-color:var(--no)}.problems li{color:var(--no)}.run+.run{border-top:1px solid var(--line);margin-top:16px}
"""


def render(st: State) -> str:
    problems = ("<section class='problems'><h2>Problems</h2><ul>" + "".join(f"<li>{e(p)}</li>" for p in st.problems)
                + "</ul></section>") if st.problems else ""
    body = "".join([_header(st), problems, _kpis(st), _positions(st), _scorecard(st), _decisions(st), _spend(st),
                    _activity(st)])
    return (f"<!doctype html><html lang='en'><head><meta charset='utf-8'>"
            f"<meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<meta http-equiv='refresh' content='{REFRESH_SECONDS}'><title>quantdesk</title>"
            f"<style>{CSS}</style></head><body><main>{body}<p class='note'>Research and paper trading only. "
            f"Not financial advice. Rebuild with <code>quantdesk dashboard</code>.</p></main></body></html>")


def write(desk, path: Optional[Path] = None) -> Path:
    path = Path(path) if path else desk.settings.data_dir / "dashboard.html"
    st = collect(desk)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(render(st), encoding="utf-8")
    tmp.replace(path)
    return path
