"""quantdesk command line.

  quantdesk doctor                      keys, services, budget, schedule (no model calls)
  quantdesk screen [SYM ...]            Python screen only (free)
  quantdesk research SYM                full AI analysis of one symbol, report only (no journal, no order)
  quantdesk scan [--no-send] [--dry-run] [--symbols A,B]   the daily job
  quantdesk reconcile                   sync orders, cancel stale entries, enforce time stops
  quantdesk status                      PAPER account, positions, open orders, open plans
  quantdesk score                       AI vs baseline vs SPY scorecard
  quantdesk dashboard [--open]          write data/dashboard.html (also rebuilt by every `auto` tick)
  quantdesk kill | unkill               create / remove the kill switch file
  quantdesk schedule install|uninstall|status
  quantdesk auto                        what the schedule runs: scan after the close, reconcile mid-morning
"""
from __future__ import annotations

import argparse
import fcntl
import json
import logging
import os
import plistlib
import shutil
import subprocess
import sys
from datetime import datetime, time, timezone
from pathlib import Path

from quantdesk import config

LABEL = "com.quantdesk.auto"
PLIST = Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"
SCAN_AFTER = time(16, 20)        # New York time; Alpaca's daily bar is final by then
RECONCILE_AFTER = time(10, 0)


def _desk(broker: bool = True):
    from quantdesk.pipeline import Desk
    return Desk.open(broker=broker)


def cmd_doctor(args) -> int:
    s = config.load()
    print(f"Universe: {len(s.universe)} symbols · roles: " +
          ", ".join(f"{k}={v.backend}:{v.model}" for k, v in s.roles.items()))
    for k in ("GEMINI_API_KEY", "ALPACA_KEY", "ALPACA_SECRET", "SEC_USER_AGENT"):
        print(f"  {k:16s} {'set' if os.environ.get(k) else '-'}")
    if os.environ.get("ANTHROPIC_API_KEY"):
        print("  ANTHROPIC_API_KEY is set in this shell; quantdesk strips it so claude -p uses your Claude plan.")
    claude = os.environ.get("CLAUDE_BIN") or shutil.which("claude")
    print(f"  claude CLI       {claude or 'NOT FOUND'}")
    try:
        from quantdesk.broker.alpaca_paper import AlpacaPaper
        b = AlpacaPaper.from_settings(s)
        a, c = b.account(), b.clock()
        print(f"  Alpaca PAPER     {a.get('status')} · equity ${float(a['equity']):,.2f} · market "
              f"{'open' if c.get('is_open') else 'closed'} (next open {c.get('next_open')})")
    except Exception as e:
        print(f"  Alpaca PAPER     ERROR {type(e).__name__}: {e}")
    try:
        import httpx
        r = httpx.get("https://generativelanguage.googleapis.com/v1beta/models", timeout=20,
                      headers={"x-goog-api-key": os.environ.get("GEMINI_API_KEY", "")}, params={"pageSize": 200})
        names = {m["name"].split("/")[-1] for m in r.json().get("models", [])} if r.status_code == 200 else set()
        want = {v.model for v in s.roles.values() if v.backend == "gemini_api"}
        print(f"  Gemini API       {'ok' if want <= names else f'HTTP {r.status_code} / missing {want - names}'}")
    except Exception as e:
        print(f"  Gemini API       ERROR {type(e).__name__}: {e}")
    from quantdesk.llm.ledger import Ledger, start_of_today
    led = Ledger(s.data_dir / "llm_ledger.jsonl")
    print(f"  Gemini spend     today ${led.spent_usd(since=start_of_today()):.4f} of ${s.budget.max_usd_per_day:.2f} "
          f"· all time ${led.spent_usd():.4f}")
    print(f"  Kill switch      {'ON (' + str(config.ROOT / s.limits.kill_switch) + ')' if (config.ROOT / s.limits.kill_switch).exists() else 'off'}")
    print(f"  Schedule         {'installed' if PLIST.exists() else 'not installed'} ({PLIST})")
    return 0


def cmd_screen(args) -> int:
    from quantdesk.pipeline import screen_all
    desk = _desk(broker=False)
    screened, errors = screen_all(desk, [x.upper() for x in args.symbols] or desk.settings.universe)
    print(f"{'symbol':7s} {'cand':5s} {'best':18s} {'DSR':>5s} {'OOS SR':>7s} {'B&H SR':>7s} {'trades':>6s}  pos/since")
    for x in screened:
        # the passing template when there is one, else the highest-scoring one
        b = next((r for r in x.screen.results if r.template == x.screen.best), None) \
            or max(x.screen.results, key=lambda r: r.deflated_sharpe)
        print(f"{x.screen.symbol:7s} {'yes' if x.screen.candidate else '':5s} {b.template:18s} {b.deflated_sharpe:5.2f} "
              f"{b.oos.sharpe:7.2f} {b.buy_hold_oos.sharpe:7.2f} {b.oos.trades:6d}  "
              f"{'long' if b.current_position else 'flat'}/{b.bars_since_entry if b.bars_since_entry is not None else '-'}")
    for e in errors:
        print("ERROR", e)
    return 0


def cmd_research(args) -> int:
    from quantdesk.pipeline import research
    a, path = research(_desk(), args.symbol)
    print(f"AI: {a.ai.final if a.ai else 'n/a'} · baseline: {a.baseline.final if a.baseline else 'n/a'}")
    for n in a.notes:
        print("  " + n)
    print(f"Report: {path}")
    return 0


def cmd_scan(args) -> int:
    from quantdesk.pipeline import scan
    syms = [x.strip().upper() for x in args.symbols.split(",")] if args.symbols else None
    r = scan(_desk(), syms, send_orders=False if args.no_send else None, dry_run=args.dry_run)
    cands = sum(x.screen.candidate for x in r.screened)
    print(f"Run {r.run_id}: screened {len(r.screened)}, candidates {cands}, analysed {len(r.analyses)}")
    for a in r.analyses:
        p = a.ai.plan if a.ai else None
        print(f"  {a.symbol:6s} AI {a.ai.final if a.ai else '-':10s} baseline {a.baseline.final if a.baseline else '-':10s}"
              + (f" buy {p.qty} @ {p.entry:.2f} stop {p.stop:.2f}" if p else "") + (f"  [{len(a.orders)} orders sent]" if a.orders else ""))
    for e in r.errors:
        print("  ERROR", e)
    print(f"Report: {r.report_path}")
    return 0


def cmd_reconcile(args) -> int:
    from quantdesk.pipeline import reconcile
    for act in reconcile(_desk()):
        print(json.dumps(act, default=str))
    return 0


def cmd_status(args) -> int:
    desk = _desk()
    a = desk.broker.account()
    print(f"PAPER equity ${float(a['equity']):,.2f} · cash ${float(a['cash']):,.2f} · last close ${float(a['last_equity']):,.2f}")
    for p in desk.broker.positions():
        print(f"  position {p['symbol']:6s} {p['qty']:>6s} @ {float(p['avg_entry_price']):.2f} · "
              f"value ${float(p['market_value']):,.2f} · P&L ${float(p['unrealized_pl']):,.2f}")
    for o in desk.broker.open_orders(nested=True):
        legs = ", ".join(f"{l['type']} {l.get('limit_price') or l.get('stop_price')}" for l in o.get("legs") or [])
        print(f"  open {o['side']} {o['qty']} {o['symbol']} {o['type']} {o.get('limit_price')} ({o['status']}) {legs}")
    for p in desk.journal.open_plans("ai"):
        print(f"  plan {p.symbol} run {p.run_id}: {p.qty} @ {p.entry} stop {p.stop} T1 {p.target_1} T2 {p.target_2} "
              f"time stop {p.time_stop}")
    return 0


def cmd_score(args) -> int:
    from quantdesk import score
    desk = _desk(broker=False)
    print(score.report(desk.journal, desk.bars_fn, desk.settings.costs, desk.settings.benchmark))
    return 0


def cmd_kill(args) -> int:
    s = config.load()
    p = config.ROOT / s.limits.kill_switch
    if args.cmd == "kill":
        p.write_text(f"kill switch set {datetime.now(timezone.utc).isoformat()}\n")
        print(f"Kill switch ON: {p}. Every new trade is blocked until `quantdesk unkill`.")
    else:
        p.unlink(missing_ok=True)
        print("Kill switch off.")
    return 0


def cmd_dashboard(args) -> int:
    from quantdesk import dashboard
    path = dashboard.write(_desk())
    print(f"Dashboard: {path}")
    if args.open:
        subprocess.run(["open", str(path)])
    return 0


def _plist() -> dict:
    s = config.load()
    logs = s.data_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    claude = os.environ.get("CLAUDE_BIN") or shutil.which("claude") or str(Path.home() / ".local/bin/claude")
    path = ":".join(dict.fromkeys([str(Path(claude).parent), str(Path(sys.executable).parent),
                                   "/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin"]))
    return {
        "Label": LABEL,
        "ProgramArguments": [sys.executable, "-m", "quantdesk.cli", "auto"],
        "WorkingDirectory": str(config.ROOT),
        "EnvironmentVariables": {"PATH": path, "HOME": str(Path.home()), "CLAUDE_BIN": claude},
        # Wall-clock times (:05 and :35 each hour); `auto` decides whether anything is due. StartInterval was
        # unreliable here (pended, never fired); a missed calendar slot runs on wake.
        "StartCalendarInterval": [{"Minute": 5}, {"Minute": 35}],
        "RunAtLoad": False,
        "StandardOutPath": str(logs / "auto.log"),
        "StandardErrorPath": str(logs / "auto.log"),
    }


def cmd_schedule(args) -> int:
    uid = os.getuid()
    if args.action == "install":
        PLIST.parent.mkdir(parents=True, exist_ok=True)
        if PLIST.exists():
            subprocess.run(["launchctl", "bootout", f"gui/{uid}", str(PLIST)], capture_output=True)
        PLIST.write_bytes(plistlib.dumps(_plist()))
        r = subprocess.run(["launchctl", "bootstrap", f"gui/{uid}", str(PLIST)], capture_output=True, text=True)
        print(f"Installed {PLIST}" + (f" (launchctl: {r.stderr.strip()})" if r.returncode else ""))
        print("At :05 and :35 each hour `quantdesk auto` checks what is due: reconcile after 10:00 ET while the market is "
              "open, scan after 16:20 ET on trading days. Logs: data/logs/auto.log")
    elif args.action == "uninstall":
        subprocess.run(["launchctl", "bootout", f"gui/{uid}", str(PLIST)], capture_output=True)
        PLIST.unlink(missing_ok=True)
        print("Schedule removed.")
    else:
        r = subprocess.run(["launchctl", "print", f"gui/{uid}/{LABEL}"], capture_output=True, text=True)
        print("loaded" if r.returncode == 0 else "not loaded", f"· plist {'present' if PLIST.exists() else 'absent'}")
    return 0


def _ran_today(journal, kind: str, today) -> bool:
    """True once a run of `kind` finished today, or after two attempts today (so a crashing run can't loop)."""
    from quantdesk.pipeline import NY
    attempts = 0
    for r in journal.runs():
        if r["kind"] == kind and datetime.fromisoformat(r["started"]).astimezone(NY).date() == today:
            attempts += 1
            if r.get("status") in ("ok", "errors"):
                return True
    return attempts >= 2


def cmd_auto(args) -> int:
    """Run whatever is due. Safe to call any time; a lock stops overlapping runs."""
    from quantdesk.pipeline import ny_now
    s = config.load()
    s.data_dir.mkdir(parents=True, exist_ok=True)
    lock = open(s.data_dir / "auto.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another quantdesk run is in progress")
        return 0
    now = ny_now()
    stamp = now.strftime("%Y-%m-%d %H:%M ET")
    (s.data_dir / "last_auto.txt").write_text(stamp + "\n")   # heartbeat: shows the schedule is firing
    if now.weekday() >= 5:
        return 0
    desk = _desk()
    try:
        return _auto(desk, s, now, stamp)
    finally:
        try:
            from quantdesk import dashboard
            dashboard.write(desk)
        except Exception as e:                      # the dashboard must never break the schedule
            print(f"[{stamp}] dashboard not written: {type(e).__name__}: {e}")


def _auto(desk, s, now, stamp) -> int:
    from quantdesk.pipeline import reconcile, scan
    clock = desk.broker.clock()
    today = now.date()
    if clock.get("is_open") and now.time() >= RECONCILE_AFTER and not _ran_today(desk.journal, "reconcile", today):
        print(f"[{stamp}] reconcile")
        for act in reconcile(desk, today):
            print("  " + json.dumps(act, default=str))
    if now.time() >= SCAN_AFTER and not clock.get("is_open") and not _ran_today(desk.journal, "scan", today):
        last_bar = desk.bars(s.benchmark).index[-1].date()
        if last_bar != today:
            print(f"[{stamp}] no session today (last bar {last_bar}); no scan")
            desk.journal.start_run(f"{now:%Y%m%d}-noscan", "scan", {"skipped": f"no bar for {today}"})
            desk.journal.finish_run(f"{now:%Y%m%d}-noscan", "ok")
            return 0
        print(f"[{stamp}] scan")
        r = scan(desk, today=today)
        print(f"  candidates {sum(x.screen.candidate for x in r.screened)}, analysed {len(r.analyses)}, "
              f"orders sent {sum(bool(a.orders) for a in r.analyses)} · {r.report_path}")
        for e in r.errors:
            print("  ERROR", e)
    return 0


def main(argv=None) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(prog="quantdesk", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor").set_defaults(fn=cmd_doctor)
    p = sub.add_parser("screen"); p.add_argument("symbols", nargs="*"); p.set_defaults(fn=cmd_screen)
    p = sub.add_parser("research"); p.add_argument("symbol"); p.set_defaults(fn=cmd_research)
    p = sub.add_parser("scan")
    p.add_argument("--no-send", action="store_true", help="journal decisions but send no PAPER orders")
    p.add_argument("--dry-run", action="store_true", help="screen and build evidence; no model calls, no journal")
    p.add_argument("--symbols", help="comma list instead of the configured universe")
    p.set_defaults(fn=cmd_scan)
    sub.add_parser("reconcile").set_defaults(fn=cmd_reconcile)
    sub.add_parser("status").set_defaults(fn=cmd_status)
    sub.add_parser("score").set_defaults(fn=cmd_score)
    p = sub.add_parser("dashboard"); p.add_argument("--open", action="store_true", help="open it in the browser")
    p.set_defaults(fn=cmd_dashboard)
    sub.add_parser("kill").set_defaults(fn=cmd_kill)
    sub.add_parser("unkill").set_defaults(fn=cmd_kill)
    p = sub.add_parser("schedule"); p.add_argument("action", choices=["install", "uninstall", "status"])
    p.set_defaults(fn=cmd_schedule)
    sub.add_parser("auto").set_defaults(fn=cmd_auto)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
