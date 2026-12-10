import json
from datetime import date, datetime, timedelta

from quantdesk.llm.ledger import Ledger, start_of_today
from quantdesk.types import LLMCall


def _call(usd, billed=True, role="thesis"):
    return LLMCall(role=role, backend="gemini_api" if billed else "claude_cli", model="m", usd=usd, billed=billed,
                   input_tokens=10, output_tokens=5)


def test_record_has_every_field(tmp_path):
    led = Ledger(tmp_path / "sub" / "llm.jsonl")
    led.record(_call(0.01), "run-1", attempt=1)
    row = json.loads((tmp_path / "sub" / "llm.jsonl").read_text().splitlines()[0])
    for f in LLMCall.model_fields:
        assert f in row
    assert row["run_id"] == "run-1" and row["role"] == "thesis" and row["attempt"] == 1
    assert datetime.fromisoformat(row["ts"]).tzinfo is not None


def test_spent_counts_billed_only_and_filters(tmp_path):
    led = Ledger(tmp_path / "llm.jsonl")
    led.record(_call(0.10), "a")
    led.record(_call(0.20), "b")
    led.record(_call(5.00, billed=False), "a")
    failed = _call(0.05)
    failed.ok = False
    led.record(failed, "a")
    assert led.spent_usd() == 0.35
    assert led.spent_usd(run_id="a") == 0.15
    assert led.spent_usd(since=date.today()) == 0.35
    assert led.spent_usd(since=datetime.now() + timedelta(minutes=1)) == 0.0


def test_old_rows_and_garbage_ignored(tmp_path):
    p = tmp_path / "llm.jsonl"
    yesterday = (start_of_today() - timedelta(hours=1)).isoformat()
    p.write_text(json.dumps({"ts": yesterday, "run_id": "x", "usd": 1.0, "billed": True}) + "\nnot json\n")
    led = Ledger(p)
    led.record(_call(0.5), "x")
    assert led.spent_usd(since=start_of_today()) == 0.5
    assert led.spent_usd(run_id="x") == 1.5


def test_missing_file(tmp_path):
    assert Ledger(tmp_path / "none.jsonl").spent_usd() == 0.0
