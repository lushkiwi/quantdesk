import json
from datetime import timedelta

import pytest
from pydantic import BaseModel, Field

from quantdesk.config import Budget, Role, Settings
from quantdesk.llm.base import BudgetExceeded, LLMError
from quantdesk.llm.ledger import Ledger, start_of_today
from quantdesk.llm.router import LLM
from quantdesk.types import LLMCall, Verdict


class Tiny(BaseModel):
    n: int = Field(ge=0, le=10)


class FakeBackend:
    def __init__(self, name, billed, replies, usd=0.01):
        self.name, self.billed, self.replies, self.usd = name, billed, list(replies), usd
        self.prompts = []

    def complete(self, role, model, system, prompt, schema):
        self.prompts.append(prompt)
        call = LLMCall(role=role, backend=self.name, model=model, usd=self.usd, billed=self.billed)
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            r.call = call
            call.ok = False
            raise r
        return r, call


def _settings(**budget):
    return Settings(universe=("SPY",), roles={"thesis": Role("gemini_api", "gemini-4-hydrogen"),
                                              "critic": Role("claude_cli", "sonnet")},
                    budget=Budget(**budget))


def _llm(tmp_path, replies, backend="gemini_api", billed=True, run_id="r1", **budget):
    fb = FakeBackend(backend, billed, replies)
    led = Ledger(tmp_path / "llm.jsonl")
    return LLM(_settings(**budget), led, run_id, backends={backend: fb}), fb, led


def _rows(led):
    return [json.loads(x) for x in led.path.read_text().splitlines()]


def test_success_records_one_row(tmp_path):
    llm, fb, led = _llm(tmp_path, [{"n": 3}])
    obj, call = llm.ask("thesis", "sys", "p", Tiny)
    assert obj == Tiny(n=3) and call.ok
    rows = _rows(led)
    assert len(rows) == 1 and rows[0]["run_id"] == "r1" and rows[0]["role"] == "thesis" and rows[0]["attempt"] == 1
    assert "ts" in rows[0] and all(f in rows[0] for f in LLMCall.model_fields)


def test_validation_retry_appends_error_and_records_both(tmp_path):
    llm, fb, led = _llm(tmp_path, [{"n": 99}, {"n": 4}])
    obj, call = llm.ask("thesis", "sys", "base prompt", Tiny)
    assert obj.n == 4
    assert fb.prompts[0] == "base prompt"
    assert fb.prompts[1].startswith("base prompt") and "n: Input should be less than or equal to 10" in fb.prompts[1]
    rows = _rows(led)
    assert [r["ok"] for r in rows] == [False, True] and [r["attempt"] for r in rows] == [1, 2]
    assert rows[0]["error"].startswith("invalid")
    assert led.spent_usd(run_id="r1") == pytest.approx(0.02)


def test_invalid_twice_raises(tmp_path):
    llm, fb, led = _llm(tmp_path, [{"n": -1}, {"x": 1}])
    with pytest.raises(LLMError) as ei:
        llm.ask("thesis", "sys", "p", Tiny)
    assert ei.value.kind == "invalid" and len(_rows(led)) == 2


def test_backend_invalid_is_retried_other_errors_are_not(tmp_path):
    call = LLMCall(role="thesis", backend="gemini_api", model="m")
    llm, fb, led = _llm(tmp_path, [LLMError("not json", call, "invalid"), {"n": 1}])
    assert llm.ask("thesis", "s", "p", Tiny)[0].n == 1
    assert "not json" in fb.prompts[1]
    llm, fb, led = _llm(tmp_path / "b", [LLMError("slow", call, "timeout"), {"n": 1}])
    with pytest.raises(LLMError) as ei:
        llm.ask("thesis", "s", "p", Tiny)
    assert ei.value.kind == "timeout" and len(fb.prompts) == 1
    assert _rows(led)[0]["kind"] == "timeout"


def test_run_budget_blocks_billed_calls(tmp_path):
    llm, fb, led = _llm(tmp_path, [{"n": 1}], max_usd_per_run=0.05, max_usd_per_day=10)
    led.record(LLMCall(role="thesis", backend="gemini_api", model="m", usd=0.05), "r1")
    led.record(LLMCall(role="thesis", backend="gemini_api", model="m", usd=0.50), "other-run")
    with pytest.raises(BudgetExceeded) as ei:
        llm.ask("thesis", "s", "p", Tiny)
    assert ei.value.kind == "budget" and fb.prompts == []
    assert _rows(led)[-1]["kind"] == "budget"


def test_day_budget_counts_other_runs_today_only(tmp_path):
    llm, fb, led = _llm(tmp_path, [{"n": 1}], max_usd_per_run=10, max_usd_per_day=1.0)
    old = (start_of_today() - timedelta(hours=2)).isoformat()
    with led.path.open("w") as f:
        f.write(json.dumps({"ts": old, "run_id": "y", "usd": 5.0, "billed": True}) + "\n")
    led.record(LLMCall(role="thesis", backend="gemini_api", model="m", usd=0.6), "earlier")
    assert llm.ask("thesis", "s", "p", Tiny)[0].n == 1
    led.record(LLMCall(role="thesis", backend="gemini_api", model="m", usd=0.4), "earlier")
    with pytest.raises(BudgetExceeded):
        llm.ask("thesis", "s", "p", Tiny)


def test_budget_checked_before_the_retry(tmp_path):
    fb = FakeBackend("gemini_api", True, [{"n": 99}, {"n": 1}], usd=0.05)
    led = Ledger(tmp_path / "llm.jsonl")
    llm = LLM(_settings(max_usd_per_run=0.05), led, "r1", backends={"gemini_api": fb})
    with pytest.raises(BudgetExceeded):
        llm.ask("thesis", "s", "p", Tiny)
    assert len(fb.prompts) == 1


def test_unbilled_backend_ignores_budget(tmp_path):
    llm, fb, led = _llm(tmp_path, [{"n": 2}], backend="claude_cli", billed=False, max_usd_per_run=0.0)
    led.record(LLMCall(role="critic", backend="gemini_api", model="m", usd=9), "r1")
    assert llm.ask("critic", "s", "p", Tiny)[0].n == 2


def test_dry_run(tmp_path):
    llm, fb, led = _llm(tmp_path, [])
    llm.dry_run = True
    obj, call = llm.ask("thesis", "s", "p", Verdict)
    assert obj is None and call.usd == 0 and call.model == "gemini-4-hydrogen" and fb.prompts == []


def test_unknown_role(tmp_path):
    llm, _, _ = _llm(tmp_path, [])
    with pytest.raises(ValueError):
        llm.ask("nobody", "s", "p", Tiny)


def test_default_backends_and_timeouts(tmp_path):
    llm = LLM(_settings(), Ledger(tmp_path / "l.jsonl"), "r")
    assert llm.backend("gemini_api").timeout == 180 and llm.backend("claude_cli").timeout == 300
    assert llm.backend("gemini_api").billed and not llm.backend("claude_cli").billed
