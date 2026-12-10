"""risk/levels.py: prices come only from last close, ATR and bounded multiples."""
import math

import pytest

from quantdesk.risk.levels import plan_levels, round_cents, round_down_cents, verdict_bounds
from quantdesk.types import Verdict


def test_basic_levels():
    assert plan_levels(100.0, 2.0, (1.5, 2.0, 3.0)) == (100.0, 97.0, 106.0, 109.0)


def test_accepts_verdict_mapping_and_object():
    v = Verdict(verdict="GO", p_win=0.6, stop_atr=1.5, target_1_r=2.0, target_2_r=3.0, horizon_days=20,
                reasons=["x"], agree_with_critic=True)
    assert plan_levels(100.0, 2.0, v) == (100.0, 97.0, 106.0, 109.0)
    assert plan_levels(100.0, 2.0, {"stop_atr": 1.5, "target_1_r": 2.0, "target_2_r": 3.0}) == (100.0, 97.0, 106.0, 109.0)


def test_stop_rounds_down_entry_and_targets_to_nearest_cent():
    # entry 123.456 -> 123.46; stop 123.46 - 1.3 * 1.237 = 121.8519 -> 121.85 (down); R = 1.61
    entry, stop, t1, t2 = plan_levels(123.456, 1.237, (1.3, 1.7, 2.6))
    assert entry == 123.46
    assert stop == 121.85
    r = entry - stop
    assert t1 == round(123.46 + 1.7 * r, 2) == 126.20   # 126.197 -> 126.20
    assert t2 == 127.65                                  # 127.646 -> 127.65


def test_stop_is_rounded_down_even_when_nearest_would_round_up():
    # 50 - 1.0 * 0.996 = 49.004 -> 49.00 ; 50 - 1.0 * 0.991 = 49.009 -> 49.00 (nearest would be 49.01)
    assert plan_levels(50.0, 0.991, (1.0, 1.5, 2.0))[1] == 49.00


def test_float_noise_does_not_floor_a_cent_away():
    # 100.1 - 3.1 is 96.99999999999999 in floats; the stop must stay 97.00
    assert round_down_cents(100.1 - 3.1) == 97.00
    assert round_cents(1.005) == 1.01      # half-up on the decimal value, not the binary float
    assert round_down_cents(1.019) == 1.01


@pytest.mark.parametrize("mult", [
    (0.99, 2.0, 3.0),      # stop_atr below 1.0
    (3.01, 2.0, 3.0),      # stop_atr above 3.0
    (1.5, 0.5, 3.0),       # target_1_r below 1.0
    (1.5, 3.5, 4.0),       # target_1_r above 3.0
    (1.5, 1.2, 1.4),       # target_2_r below 1.5
    (1.5, 2.0, 5.5),       # target_2_r above 5.0
    (1.5, 3.0, 2.0),       # T2 below T1
    (float("nan"), 2.0, 3.0),
    (True, 2.0, 3.0),
    ("1.5", 2.0, 3.0),
    (1.5, 2.0),
])
def test_bounds_enforced_for_plain_numbers(mult):
    with pytest.raises(ValueError):
        plan_levels(100.0, 2.0, mult)


def test_bounds_come_from_verdict():
    assert verdict_bounds("stop_atr") == (1.0, 3.0)
    assert verdict_bounds("target_1_r") == (1.0, 3.0)
    assert verdict_bounds("target_2_r") == (1.5, 5.0)


@pytest.mark.parametrize("close,atr", [(0, 2), (-5, 2), (100, 0), (100, -1), (100, math.inf), (math.nan, 2), (100, None)])
def test_bad_price_or_atr(close, atr):
    with pytest.raises(ValueError):
        plan_levels(close, atr, (1.5, 2.0, 3.0))


def test_stop_must_stay_positive():
    with pytest.raises(ValueError):
        plan_levels(5.0, 2.0, (3.0, 2.0, 3.0))


def test_long_only_ordering():
    for close, atr, m in [(100, 2, (1, 1, 1.5)), (7.33, 0.41, (2.2, 1.9, 4.4)), (812.1, 19.7, (3, 3, 5))]:
        e, s, t1, t2 = plan_levels(close, atr, m)
        assert s < e < t1 <= t2
