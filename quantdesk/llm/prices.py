"""Gemini API prices in USD per 1M tokens (input, output), by model and date. Thinking tokens bill as output.

Each model has a list of (first_day, input, output) rows; the row with the latest first_day <= the call
date applies. "Until 2026-11-30 then X" means 2026-11-30 is the last day at the old price.
Cached prompt tokens are charged at the full input price (an upper bound; the API discounts them).
"""
from __future__ import annotations

from datetime import date

_START = date(2000, 1, 1)

PRICES: dict[str, list[tuple[date, float, float]]] = {
    "gemini-4-hydrogen": [(_START, 1.50, 7.50)],
    "gemini-4-neon": [(_START, 3.00, 15.00)],
    "gemini-4-argon": [(_START, 2.00, 10.00), (date(2026, 12, 1), 4.00, 20.00)],
    "gemini-4-carbon": [(_START, 2.00, 10.00), (date(2026, 12, 1), 4.00, 20.00)],
    "gemini-3.8-flash": [(_START, 0.75, 3.75), (date(2027, 1, 1), 1.50, 7.50)],
}


def _key(model: str) -> str:
    name = model.removeprefix("models/")
    if name in PRICES:
        return name
    # Versioned names such as "gemini-4-neon-001" price like their base model.
    matches = [k for k in PRICES if name.startswith(k + "-")]
    if not matches:
        raise KeyError(f"no price for model {model!r}; add it to quantdesk/llm/prices.py")
    return max(matches, key=len)


def price(model: str, day: date | None = None) -> tuple[float, float]:
    """(input, output) USD per 1M tokens for `model` on `day` (default today). KeyError if unknown."""
    day = day or date.today()
    rows = [r for r in PRICES[_key(model)] if r[0] <= day]
    _, pin, pout = max(rows, key=lambda r: r[0])
    return pin, pout


def cost_usd(model: str, input_tokens: int, output_tokens: int, thinking_tokens: int = 0,
             day: date | None = None) -> float:
    """USD for one call. `input_tokens` includes cached tokens; thinking tokens bill as output."""
    pin, pout = price(model, day)
    return (input_tokens * pin + (output_tokens + thinking_tokens) * pout) / 1e6
