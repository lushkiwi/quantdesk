from datetime import date, datetime

from quantdesk.dashboard import State, ladder, md_to_html, reasoning_parts, render, report_sections
from quantdesk.types import Decision, OrderPlan

REPORT = """# Scan 2026-11-30 · run r1

| symbol | candidate | best strategy | best deflated Sharpe | AI | baseline |
|---|---|---|---|---|---|
| GE | yes | rel_strength | 0.97 | GO SMALLER | GO |

## GE

- AI: **GO SMALLER** · buy 2
- sent 2 PAPER bracket order(s)

### Thesis (gemini)
Direction **long**, relies on `rel_strength`.

### Verdict (opus)
**GO SMALLER** · p_win 0.45
- reason one

### Hard rules (AI decision)

| check | result | detail |
|---|---|---|
| kelly | ok | fine |

<details><summary>Evidence given to the models</summary>

## Price and risk metrics
- headline <script>alert(1)</script>

</details>

## CRWD

- AI: **NO-GO**, no order
"""


def test_report_sections_split_on_analysed_symbols_only():
    secs = report_sections(REPORT, {"GE", "CRWD"})
    assert set(secs) == {"GE", "CRWD"}
    assert "## Price and risk metrics" in secs["GE"]          # evidence sub-heading stays inside GE
    assert "CRWD" not in secs["GE"] and "NO-GO" in secs["CRWD"]


def test_reasoning_parts_drop_summary_and_extract_evidence():
    parts = dict(reasoning_parts(report_sections(REPORT, {"GE", "CRWD"})["GE"]))
    assert list(parts) == ["Thesis (gemini)", "Verdict (opus)", "Hard rules (AI decision)",
                           "Evidence given to the models"]
    assert "sent 2 PAPER" not in "".join(parts.values())
    assert "</details>" not in parts["Evidence given to the models"]


def test_md_to_html_escapes_everything_but_its_own_markup():
    out = md_to_html("- headline <script>alert(1)</script> **bold** `code`\n\n| a | b |\n|---|---|\n| <i>x</i> | 2 |")
    assert "<script>" not in out and "&lt;script&gt;" in out
    assert "<strong>bold</strong>" in out and "<code>code</code>" in out
    assert "<table>" in out and "&lt;i&gt;x&lt;/i&gt;" in out


def test_ladder_clamps_price_outside_range():
    html = ladder(90, 100, 110, 120, 200)
    assert "left:100.0%" in html


def test_render_full_page_without_broker():
    plan = OrderPlan(symbol="GE", qty=2, entry=331.7, stop=310.85, target_1=362.98, target_2=394.25, risk_usd=41.7,
                     notional=663.4, time_stop=date(2026, 12, 30), entry_expires=date(2026, 12, 2), run_id="r1")
    d = Decision(run_id="r1", symbol="GE", as_of=date(2026, 11, 30), source="ai", final="GO SMALLER", plan=plan,
                 p_win=0.45, template="rel_strength", notes=["note <b>"])
    st = State(now=datetime(2026, 12, 1, 14, 0), decisions=[d],
               runs=[{"run_id": "r1", "kind": "scan", "status": "ok", "notes": {"candidates": 4}}],
               reasoning={("r1", "GE"): report_sections(REPORT, {"GE"})["GE"]},
               positions=[{"symbol": "GE", "qty": "2", "avg_entry_price": "331.36", "current_price": "336.4",
                           "unrealized_pl": "10.08", "unrealized_plpc": "0.015", "market_value": "672.8"}],
               plan_states={("r1", "GE", "ai"): ("open", None)}, problems=["Alpaca: down"])
    page = render(st)
    assert page.startswith("<!doctype html>")
    assert "Verdict (opus)" in page and "<details open><summary>Verdict (opus)" in page
    assert "note &lt;b&gt;" in page and "Alpaca: down" in page
    assert "class='ladder'" in page
