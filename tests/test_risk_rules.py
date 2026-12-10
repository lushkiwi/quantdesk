"""risk/rules.py: every hard rule, the sizing math and the order-plan dates."""
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone

import pytest

from quantdesk.config import Costs, Limits, Settings
from quantdesk.risk import rules
from quantdesk.types import AccountState, DataPack, HistoryState, RuleCheck

TODAY = date(2026, 11, 25)          # a Wednesday
NOW = datetime(2026, 11, 25, 22, 0, tzinfo=timezone.utc)
SETTINGS = Settings(universe=("TEST",))


def pack(**kw):
    p = dict(symbol="TEST", as_of=TODAY, last_close=100.0,
             metrics={"last_close": 100.0, "atr14": 2.0, "adv20_usd": 1e9})
    p.update(kw)
    return DataPack(**p)


def account(**kw):
    a = dict(equity=100_000.0, last_equity=100_000.0)
    a.update(kw)
    return AccountState(**a)


def run(tmp_path, *, pk=None, judge="GO", p_win=0.6, stop_atr=1.5, t1=2.0, t2=3.0, horizon=20, unpaid=(),
        acct=None, hist=None, settings=SETTINGS, source="ai", today=TODAY, now=NOW):
    return rules.evaluate(pk or pack(), judge, p_win, stop_atr, t1, t2, horizon, list(unpaid), acct or account(),
                          hist or HistoryState(), settings, source, "r1", today, now=now, root=tmp_path)


def chk(d, name) -> RuleCheck:
    return next(c for c in d.rule_checks if c.name == name)


def with_limits(**kw):
    return replace(SETTINGS, limits=replace(Limits(), **kw))


# ---------------------------------------------------------------- the good path
def test_good_trade_all_checks_recorded_in_order(tmp_path):
    d = run(tmp_path)
    assert d.final == "GO"
    assert [c.name for c in d.rule_checks] == list(rules.CHECK_ORDER)
    assert all(c.passed for c in d.rule_checks)
    # entry 100, stop 97 (R=3), T1 106, T2 109. caps: risk 1000/3=333, position 20000/100=200, ADV 100000,
    # gap 3000/(3+4)=428, exposure 1000 -> 200 shares, position cap binds.
    p = d.plan
    assert (p.entry, p.stop, p.target_1, p.target_2, p.qty) == (100.0, 97.0, 106.0, 109.0, 200)
    assert p.risk_usd == 600.0 and p.notional == 20_000.0
    assert chk(d, "cap_position").effect == "cap"
    assert p.source == "ai" and p.run_id == "r1" and d.p_win == 0.6


def test_failing_checks_are_still_recorded(tmp_path):
    (tmp_path / "KILL").touch()
    d = run(tmp_path, pk=pack(as_of=TODAY - timedelta(days=10)))
    assert [c.name for c in d.rule_checks] == list(rules.CHECK_ORDER)
    assert not chk(d, "kill_switch").passed and not chk(d, "data_age").passed
    assert chk(d, "daily_loss").passed


# ---------------------------------------------------------------- levels and inputs
def test_bad_multiples_block_not_crash(tmp_path):
    d = run(tmp_path, stop_atr=0.5)
    assert d.final == "NO-GO" and d.plan is None
    assert chk(d, "levels").effect == "block" and "stop_atr" in chk(d, "levels").detail
    assert [c.name for c in d.rule_checks] == list(rules.CHECK_ORDER)
    assert chk(d, "quantity").effect == "block"


def test_missing_atr_blocks(tmp_path):
    d = run(tmp_path, pk=pack(metrics={"adv20_usd": 1e9}))
    assert d.final == "NO-GO" and chk(d, "levels").effect == "block"


@pytest.mark.parametrize("kw", [dict(horizon=4), dict(horizon=61), dict(p_win=1.2), dict(p_win=float("nan")),
                                dict(judge="MAYBE")])
def test_bad_inputs_block(tmp_path, kw):
    d = run(tmp_path, **kw)
    assert d.final == "NO-GO" and chk(d, "inputs").effect == "block"


def test_reward_risk_min(tmp_path):
    d = run(tmp_path, t1=1.4, t2=3.0)
    assert d.final == "NO-GO" and chk(d, "reward_risk").effect == "block"
    assert run(tmp_path, t1=1.5, t2=3.0).final == "GO"


def test_stop_distance_min(tmp_path):
    d = run(tmp_path, stop_atr=1.5, settings=with_limits(min_stop_atr=2.0))
    assert chk(d, "stop_distance").effect == "block" and d.final == "NO-GO"


def test_entry_gap_recorded(tmp_path):
    d = run(tmp_path, settings=with_limits(max_entry_gap_pct=0.0))
    assert chk(d, "entry_gap").passed      # entry is the last close
    d = run(tmp_path, pk=pack(last_close=100.004), settings=with_limits(max_entry_gap_pct=0.001))
    assert chk(d, "entry_gap").effect == "block"   # cent rounding moves the entry 0.004%


# ---------------------------------------------------------------- account and history rules
def test_kill_switch_injectable_root(tmp_path):
    assert chk(run(tmp_path), "kill_switch").passed
    (tmp_path / "KILL").touch()
    d = run(tmp_path)
    assert d.final == "NO-GO" and d.plan is None and chk(d, "kill_switch").effect == "block"
    (tmp_path / "STOP").touch()
    assert run(tmp_path, settings=with_limits(kill_switch="STOP")).final == "NO-GO"


@pytest.mark.parametrize("days,ok", [(0, True), (3, True), (4, True), (5, False), (-1, False)])
def test_data_age(tmp_path, days, ok):
    d = run(tmp_path, pk=pack(as_of=TODAY - timedelta(days=days)))
    assert chk(d, "data_age").passed is ok
    assert (d.final == "GO") is ok


@pytest.mark.parametrize("as_of", [date(2026, 11, 27), date(2026, 11, 26)])
def test_weekend_and_holiday_age_pass(tmp_path, as_of):
    # Monday run: Friday's bar is 3 days old; Thursday's bar (Friday holiday) is 4 days old. Both pass.
    monday = date(2026, 11, 30)
    d = run(tmp_path, pk=pack(as_of=as_of), today=monday, now=NOW + timedelta(days=5))
    assert chk(d, "data_age").passed and d.final == "GO"


@pytest.mark.parametrize("equity,ok", [(98_001, True), (98_000, False), (97_000, False), (105_000, True)])
def test_daily_loss_limit(tmp_path, equity, ok):
    d = run(tmp_path, acct=account(equity=equity, last_equity=100_000))
    assert chk(d, "daily_loss").passed is ok
    if not ok:
        assert d.final == "NO-GO"


def test_max_open_positions_counts_pending_orders(tmp_path):
    a = account(positions={"A": 1000, "B": 1000, "C": 1000, "D": 1000}, open_order_symbols=["E"])
    d = run(tmp_path, acct=a)
    assert chk(d, "open_positions").effect == "block"
    a = account(positions={"A": 1000, "B": 1000, "C": 1000}, open_order_symbols=["A", "E"])
    assert chk(run(tmp_path, acct=a), "open_positions").passed


def test_symbol_already_held_or_ordered(tmp_path):
    assert chk(run(tmp_path, acct=account(positions={"TEST": 500})), "symbol_clear").effect == "block"
    assert chk(run(tmp_path, acct=account(open_order_symbols=["test"])), "symbol_clear").effect == "block"


def test_gross_exposure_and_headroom_cap(tmp_path):
    # 100k equity, cap 100k; 95k used (positions + open orders) -> headroom 5000 -> 50 shares
    a = account(positions={"A": 60_000}, open_order_symbols=["B"], open_order_notional={"B": 35_000})
    d = run(tmp_path, acct=a)
    assert d.plan.qty == 50 and chk(d, "cap_exposure").effect == "cap"
    a = account(positions={"A": 70_000}, open_order_notional={"B": 30_000}, open_order_symbols=["B"])
    d = run(tmp_path, acct=a)
    assert chk(d, "gross_exposure").effect == "block" and d.final == "NO-GO"


def test_cooloff(tmp_path):
    hist = HistoryState(consecutive_losses=3, last_loss_time=NOW - timedelta(hours=5))
    d = run(tmp_path, hist=hist)
    assert d.final == "NO-GO" and chk(d, "cooloff").effect == "block"
    hist = HistoryState(consecutive_losses=3, last_loss_time=NOW - timedelta(hours=25))
    assert chk(run(tmp_path, hist=hist), "cooloff").passed
    hist = HistoryState(consecutive_losses=2, last_loss_time=NOW - timedelta(hours=1))
    assert chk(run(tmp_path, hist=hist), "cooloff").passed
    naive = HistoryState(consecutive_losses=4, last_loss_time=(NOW - timedelta(hours=2)).replace(tzinfo=None))
    assert chk(run(tmp_path, hist=naive), "cooloff").effect == "block"   # naive time treated as UTC


# ---------------------------------------------------------------- earnings and unpaid risks
@pytest.mark.parametrize("offset,inside", [(0, True), (20, True), (21, True), (22, False), (-1, False)])
def test_earnings_window(tmp_path, offset, inside):
    ne = TODAY + timedelta(days=offset)        # horizon 20 + buffer 1 -> window ends TODAY + 21
    d = run(tmp_path, pk=pack(next_earnings=ne))
    ur = chk(d, "unpaid_risks")
    if inside:
        assert f"earnings on {ne.isoformat()}" in ur.detail and ur.effect == "half"
        assert d.final == "GO SMALLER" and d.plan.qty == 100
    else:
        assert ur.passed and d.final == "GO" and d.plan.qty == 200


def test_half_size_applies_once(tmp_path):
    d = run(tmp_path, pk=pack(next_earnings=TODAY + timedelta(days=5)), unpaid=["guidance cut", "  ", "guidance cut"],
            judge="GO SMALLER")
    assert chk(d, "earnings").effect == "half" and chk(d, "unpaid_risks").effect == "half"
    assert d.plan.qty == 100             # 200 // 2, not 200 // 8
    assert chk(d, "unpaid_risks").detail.count("guidance cut") == 1


def test_half_after_min_floor(tmp_path):
    # exposure headroom 5100 -> 51 shares; half -> 25 (floor of 51 / 2)
    a = account(positions={"A": 94_900})
    d = run(tmp_path, acct=a, unpaid=["x"])
    assert d.plan.qty == 25


# ---------------------------------------------------------------- EV, Kelly, calibration
def test_ev_formula(tmp_path):
    d = run(tmp_path, p_win=0.6)
    p = 0.6 - 0.05
    cost_r = 2 * (1 + 5) / 1e4 * 100 / 3
    ev = p * (0.5 * 2 + 0.5 * 3) - (1 - p) - cost_r
    assert rules.costs_r(100, 97, 1, 5) == pytest.approx(cost_r)
    assert rules.expected_value_r(p, 2.5, cost_r) == pytest.approx(ev)
    assert f"EV {ev:+.3f}R" in chk(d, "expected_value").detail
    assert "T2 half reaches T2" in chk(d, "expected_value").detail


def test_ev_non_positive_blocks(tmp_path):
    # p = 0.33 - 0.05 = 0.28 -> EV = 0.28 * 2.5 - 0.72 - 0.04 < 0
    d = run(tmp_path, p_win=0.33)
    assert chk(d, "expected_value").effect == "block" and d.final == "NO-GO" and d.plan is None


def test_ev_uses_calibration_scale(tmp_path):
    assert chk(run(tmp_path, p_win=0.45), "expected_value").passed
    d = run(tmp_path, p_win=0.45, hist=HistoryState(calibration_scale=0.7, resolved_calls=30))
    assert chk(d, "expected_value").effect == "block"       # 0.45 * 0.7 - 0.05 = 0.265
    # a scale above 1 can never raise p
    assert rules.adjusted_p(0.5, 1.8, 0.05) == pytest.approx(0.45)
    assert rules.adjusted_p(0.01, 1.0, 0.05) == 0.0


def test_kelly_formula_and_cap(tmp_path):
    p = 0.55
    assert rules.kelly(p, 2.5) == pytest.approx(p - (1 - p) / 2.5)
    # tiny Kelly fraction: risk = 0.01 * 0.37 = 0.37% -> $370 / R 3 = 123 shares
    d = run(tmp_path, p_win=0.6, settings=with_limits(kelly_fraction=0.01))
    assert chk(d, "kelly").effect == "cap"
    assert d.plan.qty == 123 and chk(d, "cap_risk").effect == "cap"


def test_kelly_non_positive_blocks(tmp_path):
    # With real costs EV > 0 implies Kelly > 0, so the Kelly gate is reached only through a (nonsense) negative cost
    # that makes EV positive for a losing p: 0.25 x 2.5R - 0.75 + 6.67R > 0, but Kelly = 0.25 - 0.75/2.5 < 0.
    st = replace(SETTINGS, costs=Costs(fee_bps=-1000.0, slippage_bps=0.0))
    d = run(tmp_path, p_win=0.30, settings=st)
    assert chk(d, "expected_value").passed
    assert chk(d, "kelly").effect == "block" and d.final == "NO-GO"


def test_baseline_skips_ev_and_kelly(tmp_path):
    d = run(tmp_path, p_win=None, source="baseline")
    for name in ("calibration", "expected_value", "kelly"):
        c = chk(d, name)
        assert c.passed and c.effect == "ok" and "baseline" in c.detail
    assert d.final == "GO" and d.plan.qty == 200 and d.plan.source == "baseline"


def test_baseline_risk_cap_is_plain_max_risk(tmp_path):
    st = with_limits(max_position_pct=100.0)
    d = run(tmp_path, p_win=None, source="baseline", settings=st)
    assert d.plan.qty == 333 and chk(d, "cap_risk").effect == "cap"     # 1000 / 3


# ---------------------------------------------------------------- the other caps
def test_adv_cap(tmp_path):
    d = run(tmp_path, pk=pack(metrics={"atr14": 2.0, "adv20_usd": 500_000.0}))
    assert d.plan.qty == 50 and chk(d, "cap_liquidity").effect == "cap"    # 1% of 500k = 5000 / 100
    d = run(tmp_path, pk=pack(metrics={"atr14": 2.0}))
    assert chk(d, "cap_liquidity").effect == "block" and d.final == "NO-GO"


def test_gap_stress_cap(tmp_path):
    st = with_limits(max_position_pct=100.0, max_risk_pct=5.0, max_gap_loss_pct=1.0)
    d = run(tmp_path, settings=st)
    # 1% of 100k = 1000 / (R 3 + 2 * ATR 2) = 142.86 -> 142
    assert d.plan.qty == 142 and chk(d, "cap_gap_stress").effect == "cap"
    assert d.plan.qty * (3 + 2 * 2.0) <= 1000


def test_qty_below_one_is_no_go(tmp_path):
    d = run(tmp_path, acct=account(equity=200.0, last_equity=200.0))
    assert d.final == "NO-GO" and d.plan is None
    q = chk(d, "quantity")
    assert q.effect == "block" and "less than one share" in q.detail


# ---------------------------------------------------------------- labels and dates
@pytest.mark.parametrize("judge,expected", [("GO", "GO"), ("GO SMALLER", "GO SMALLER"), ("NO-GO", "NO-GO")])
def test_final_is_stricter_of_judge_and_rules(tmp_path, judge, expected):
    d = run(tmp_path, judge=judge)
    assert d.final == expected
    assert (d.plan is None) == (expected == "NO-GO")


def test_judge_go_smaller_halves(tmp_path):
    assert run(tmp_path, judge="GO SMALLER").plan.qty == 100


def test_rules_label():
    ok = RuleCheck(name="a", passed=True)
    half = RuleCheck(name="b", passed=False, effect="half")
    blk = RuleCheck(name="c", passed=False, effect="block")
    cap = RuleCheck(name="d", passed=True, effect="cap")
    assert rules.rules_label([ok, cap]) == "GO"
    assert rules.rules_label([ok, half, cap]) == "GO SMALLER"
    assert rules.rules_label([half, blk]) == "NO-GO"


@pytest.mark.parametrize("today,horizon,stop", [
    (date(2026, 11, 25), 20, date(2026, 12, 15)),   # Wed + 20 = Tue
    (date(2026, 11, 25), 10, date(2026, 12, 7)),    # Wed + 10 = Sat -> Mon
    (date(2026, 11, 25), 11, date(2026, 12, 7)),    # Sun -> Mon
    (date(2026, 11, 27), 5, date(2026, 12, 2)),
])
def test_time_stop(today, horizon, stop):
    assert rules.time_stop_date(today, horizon) == stop


@pytest.mark.parametrize("today,exp", [
    (date(2026, 11, 23), date(2026, 11, 25)),   # Mon -> Wed
    (date(2026, 11, 26), date(2026, 11, 30)),   # Thu -> Mon
    (date(2026, 11, 27), date(2026, 12, 1)),    # Fri -> Tue
    (date(2026, 11, 28), date(2026, 12, 1)),    # Sat -> Tue
])
def test_entry_expires(today, exp):
    assert rules.entry_expiry_date(today) == exp


def test_plan_dates_and_holiday_note(tmp_path):
    d = run(tmp_path, horizon=10)
    assert d.plan.time_stop == date(2026, 12, 7) and d.plan.entry_expires == date(2026, 11, 27)
    assert any("holidays" in n for n in d.notes)
