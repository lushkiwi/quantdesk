from datetime import date

import pytest

from quantdesk.llm.prices import cost_usd, price


def test_fixed_prices():
    assert price("gemini-4-hydrogen", date(2026, 11, 27)) == (1.50, 7.50)
    assert price("gemini-4-neon", date(2027, 6, 1)) == (3.00, 15.00)


def test_dated_prices():
    for m in ("gemini-4-argon", "gemini-4-carbon"):
        assert price(m, date(2026, 11, 30)) == (2.00, 10.00)
        assert price(m, date(2026, 12, 1)) == (4.00, 20.00)
    assert price("gemini-3.8-flash", date(2026, 12, 31)) == (0.75, 3.75)
    assert price("gemini-3.8-flash", date(2027, 1, 1)) == (1.50, 7.50)


def test_names_and_unknown():
    assert price("models/gemini-4-neon") == (3.00, 15.00)
    assert price("gemini-4-neon-001") == (3.00, 15.00)
    with pytest.raises(KeyError):
        price("gemini-9-unobtainium")


def test_thinking_bills_as_output():
    usd = cost_usd("gemini-4-hydrogen", 1_000_000, 100_000, thinking_tokens=100_000, day=date(2026, 11, 27))
    assert usd == pytest.approx(1.50 + 0.2 * 7.50)
