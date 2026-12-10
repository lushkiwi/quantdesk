"""Live checks against the real backends. Run with: .venv/bin/python -m pytest -m live tests/test_llm_live.py

Costs: two Gemini 4 Hydrogen calls (about $0.01 each) and two `claude -p --model sonnet` calls on the Claude plan.
"""
import os
import shutil

import pytest
from pydantic import BaseModel

from quantdesk.config import Role, Settings, load_env
from quantdesk.llm.base import schema_for
from quantdesk.llm.claude_cli import ClaudeCLI
from quantdesk.llm.gemini_api import GeminiAPI
from quantdesk.llm.ledger import Ledger
from quantdesk.llm.router import LLM
from quantdesk.types import Verdict

pytestmark = pytest.mark.live
load_env()

FILL = "Fill every field with short plausible example values for a hypothetical stock XYZ. Keep strings under 8 words."


class Prime(BaseModel):
    prime: bool


def _settings():
    return Settings(universe=("XYZ",), roles={"thesis": Role("gemini_api", "gemini-4-hydrogen"),
                                              "judge": Role("claude_cli", "sonnet")})


@pytest.mark.skipif(not os.environ.get("GEMINI_API_KEY"), reason="GEMINI_API_KEY not set")
def test_gemini_tiny_model():
    data, call = GeminiAPI().complete("test", "gemini-4-hydrogen", "Answer the question.", "Is 7 prime?",
                                      schema_for(Prime))
    assert Prime.model_validate(data).prime is True
    assert call.ok and call.billed and call.input_tokens > 0 and 0 < call.usd < 0.05


@pytest.mark.skipif(not os.environ.get("GEMINI_API_KEY"), reason="GEMINI_API_KEY not set")
def test_gemini_accepts_verdict_schema_via_router(tmp_path):
    led = Ledger(tmp_path / "llm.jsonl")
    obj, call = LLM(_settings(), led, "live").ask("thesis", FILL, "Example verdict.", Verdict)
    assert isinstance(obj, Verdict) and call.billed
    assert 0 < led.spent_usd(run_id="live") < 0.05


@pytest.mark.skipif(not (os.environ.get("CLAUDE_BIN") or shutil.which("claude")), reason="claude not installed")
def test_claude_cli_tiny_model():
    data, call = ClaudeCLI().complete("test", "sonnet", "Answer the question.", "Is 7 prime?", schema_for(Prime))
    assert Prime.model_validate(data).prime is True
    assert call.ok and not call.billed and call.input_tokens < 5000


@pytest.mark.skipif(not (os.environ.get("CLAUDE_BIN") or shutil.which("claude")), reason="claude not installed")
def test_claude_accepts_verdict_schema_via_router(tmp_path):
    led = Ledger(tmp_path / "llm.jsonl")
    obj, call = LLM(_settings(), led, "live").ask("judge", FILL, "Example verdict.", Verdict)
    assert isinstance(obj, Verdict) and not call.billed and call.input_tokens < 5000
    assert led.spent_usd() == 0.0
