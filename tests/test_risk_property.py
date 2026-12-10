"""Property tests (seeded random, no extra deps): the AI can only shrink or block a trade, never enlarge it."""
import math
import random
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone

import pytest

from quantdesk.config import Costs, Limits, Settings
from quantdesk.risk import rules
from quantdesk.types import VERDICT_ORDER, AccountState, DataPack, HistoryState

TODAY = date(2026, 11, 25)
NOW = datetime(2026, 11, 25, 22, 0, tzinfo=timezone.utc)
N = 600


def scenario(rng: random.Random):
    close = round(rng.uniform(5, 1000), rng.choice([2, 3]))
    atr = close * rng.uniform(0.005, 0.06)
    stop_atr = rng.uniform(1.0, 3.0)
    t1 = rng.uniform(1.0, 3.0)
    t2 = rng.uniform(max(1.5, t1), 5.0)
    equity = rng.uniform(1_000, 1_000_000)
    held = {f"H{i}": rng.uniform(0, equity * 0.3) for i in range(rng.randint(0, 4))}
    orders = {f"O{i}": rng.uniform(0, equity * 0.2) for i in range(rng.randint(0, 2))}
    limits = replace(
        Limits(),
        max_risk_pct=rng.uniform(0.1, 3.0),
        max_position_pct=rng.uniform(5, 60),
        max_gross_exposure_pct=rng.uniform(50, 200),
        max_adv_pct=rng.uniform(0.1, 2.0),
        gap_atr=rng.uniform(0.5, 4.0),
        max_gap_loss_pct=rng.uniform(0.5, 5.0),
        kelly_fraction=rng.uniform(0.05, 1.0),
        p_margin=rng.uniform(0.0, 0.1),
        max_open_positions=rng.randint(3, 8),
    )
    settings = Settings(universe=("X",), limits=limits,
                        costs=Costs(fee_bps=rng.uniform(0, 5), slippage_bps=rng.uniform(0, 20)))
    pack = DataPack(
        symbol="X", as_of=TODAY - timedelta(days=rng.randint(0, 5)), last_close=close,
        metrics={"atr14": atr, "adv20_usd": rng.choice([rng.uniform(1e5, 1e10), rng.uniform(1e9, 1e11)])},
        next_earnings=rng.choice([None, TODAY + timedelta(days=rng.randint(-5, 90))]),
    )
    account = AccountState(equity=equity, last_equity=equity * rng.uniform(0.97, 1.03), positions=held,
                           open_order_symbols=list(orders), open_order_notional=orders)
    history = HistoryState(consecutive_losses=rng.randint(0, 4),
                           last_loss_time=NOW - timedelta(hours=rng.uniform(0, 72)),
                           resolved_calls=rng.randint(0, 50), calibration_scale=rng.uniform(0.3, 1.0))
    common = dict(stop_atr=stop_atr, target_1_r=t1, target_2_r=t2, horizon_days=rng.randint(5, 60),
                  unpaid_risks=rng.choice([[], ["thin float"]]), account=account, history=history,
                  settings=settings, run_id="p", today=TODAY)
    return pack, common, rng.uniform(0, 1), rng.choice(list(VERDICT_ORDER))


def qty(d):
    return d.plan.qty if d.plan else 0


@pytest.mark.parametrize("seed", range(3))
def test_ai_never_sizes_above_baseline_or_any_cap(tmp_path, seed):
    rng = random.Random(seed)
    traded = 0
    for _ in range(N):
        pack, common, p_win, judge = scenario(rng)
        ai = rules.evaluate(pack, judge, p_win, source="ai", root=tmp_path, now=NOW, **common)
        base = rules.evaluate(pack, "GO", None, source="baseline", root=tmp_path, now=NOW, **common)
        assert qty(ai) <= qty(base)
        if not ai.plan:
            continue
        traded += 1
        p, lim, eq, acct = ai.plan, common["settings"].limits, common["account"].equity, common["account"]
        R, atr = p.entry - p.stop, pack.metrics["atr14"]
        gross = sum(acct.positions.values()) + sum(acct.open_order_notional.values())
        eps = 1e-6
        assert p.qty >= 1
        assert p.qty * R <= eq * lim.max_risk_pct / 100 + eps
        assert p.qty * p.entry <= eq * lim.max_position_pct / 100 + eps
        assert p.qty * p.entry <= pack.metrics["adv20_usd"] * lim.max_adv_pct / 100 + eps
        assert p.qty * (R + lim.gap_atr * atr) <= eq * lim.max_gap_loss_pct / 100 + eps
        assert p.qty * p.entry <= eq * lim.max_gross_exposure_pct / 100 - gross + eps
        # quarter Kelly risk cap
        prob = rules.adjusted_p(p_win, common["history"].calibration_scale, lim.p_margin)
        b = 0.5 * (p.target_1 - p.entry) / R + 0.5 * (p.target_2 - p.entry) / R
        assert p.qty * R <= eq * lim.kelly_fraction * rules.kelly(prob, b) + eps
        assert math.isclose(p.risk_usd, round(p.qty * R, 2)) and math.isclose(p.notional, round(p.qty * p.entry, 2))
    assert traded > N // 20, f"only {traded} of {N} scenarios traded: the property is near vacuous"


@pytest.mark.parametrize("seed", range(3))
def test_judge_cannot_loosen_rules(tmp_path, seed):
    rng = random.Random(100 + seed)
    blocked = 0
    for _ in range(N):
        pack, common, p_win, _ = scenario(rng)
        for judge in VERDICT_ORDER:
            d = rules.evaluate(pack, judge, p_win, source="ai", root=tmp_path, now=NOW, **common)
            r = rules.rules_label(d.rule_checks)
            assert VERDICT_ORDER[d.final] <= min(VERDICT_ORDER[judge], VERDICT_ORDER[r])
            if r == "NO-GO":
                blocked += judge == "GO"
                assert d.final == "NO-GO" and d.plan is None
            assert (d.plan is None) == (d.final == "NO-GO")
    assert blocked > 0


def test_kill_switch_beats_any_judge(tmp_path):
    (tmp_path / "KILL").touch()
    rng = random.Random(7)
    for _ in range(50):
        pack, common, p_win, judge = scenario(rng)
        d = rules.evaluate(pack, judge, p_win, source="ai", root=tmp_path, now=NOW, **common)
        assert d.final == "NO-GO" and d.plan is None
