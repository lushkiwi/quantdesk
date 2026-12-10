"""Order levels from the last close, ATR(14) and the judge's bounded multiples. Long-only.

The AI never writes a price: it picks `stop_atr`, `target_1_r` and `target_2_r` inside the bounds declared on
`types.Verdict`, and this module turns them into cents. The bounds are re-checked here so a caller passing plain
numbers cannot get around them.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from decimal import ROUND_FLOOR, ROUND_HALF_UP, Decimal

from quantdesk.types import Verdict

MULTIPLES = ("stop_atr", "target_1_r", "target_2_r")


def verdict_bounds(name: str) -> tuple[float | None, float | None]:
    """(ge, le) declared on `types.Verdict.<name>`."""
    lo = hi = None
    for m in Verdict.model_fields[name].metadata:
        if getattr(m, "ge", None) is not None:
            lo = m.ge
        if getattr(m, "le", None) is not None:
            hi = m.le
    return lo, hi


def _cents(x: float, rounding: str) -> float:
    # Round to 6 decimals of a cent first so float noise (96.99999999999999) does not floor a whole cent away.
    c = Decimal(repr(round(x * 100, 6))).quantize(Decimal(1), rounding=rounding)
    return float(c) / 100


def round_down_cents(x: float) -> float:
    return _cents(x, ROUND_FLOOR)


def round_cents(x: float) -> float:
    return _cents(x, ROUND_HALF_UP)


def _number(name: str, v) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(f"{name} must be a number, got {v!r}")
    v = float(v)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {v}")
    return v


def _multiples(verdict_like) -> tuple[float, float, float]:
    if isinstance(verdict_like, Mapping):
        raw = [verdict_like.get(k) for k in MULTIPLES]
    elif isinstance(verdict_like, Sequence) and not isinstance(verdict_like, (str, bytes)):
        if len(verdict_like) != 3:
            raise ValueError("expected (stop_atr, target_1_r, target_2_r)")
        raw = list(verdict_like)
    else:
        raw = [getattr(verdict_like, k, None) for k in MULTIPLES]
    out = []
    for name, v in zip(MULTIPLES, raw):
        v = _number(name, v)
        lo, hi = verdict_bounds(name)
        if (lo is not None and v < lo) or (hi is not None and v > hi):
            raise ValueError(f"{name}={v} outside the allowed range [{lo}, {hi}]")
        out.append(v)
    if out[2] < out[1]:
        raise ValueError(f"target_2_r={out[2]} is below target_1_r={out[1]}")
    return out[0], out[1], out[2]


def plan_levels(last_close: float, atr14: float, verdict_like) -> tuple[float, float, float, float]:
    """(entry, stop, target_1, target_2) for a long limit entry at the last close.

    `verdict_like` is a `Verdict`, any object or mapping with stop_atr / target_1_r / target_2_r, or a
    3-sequence of those numbers. entry = last close (nearest cent); stop = entry - stop_atr * ATR (rounded DOWN,
    so the stop is never tighter than asked); R = entry - stop using the rounded prices; T1/T2 = entry + r * R
    (nearest cent). Raises ValueError on any invalid input.
    """
    last_close = _number("last_close", last_close)
    atr14 = _number("atr14", atr14)
    if last_close <= 0:
        raise ValueError(f"last_close must be > 0, got {last_close}")
    if atr14 <= 0:
        raise ValueError(f"atr14 must be > 0, got {atr14}")
    stop_atr, t1_r, t2_r = _multiples(verdict_like)
    entry = round_cents(last_close)
    stop = round_down_cents(entry - stop_atr * atr14)
    if stop <= 0:
        raise ValueError(f"stop {stop} <= 0: ATR {atr14} x {stop_atr} is larger than the price {entry}")
    r = entry - stop
    return entry, stop, round_cents(entry + t1_r * r), round_cents(entry + t2_r * r)
