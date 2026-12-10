import json
from typing import Optional

import pytest
from pydantic import BaseModel

from quantdesk.llm.base import BudgetExceeded, LLMError, schema_for
from quantdesk.types import Critique, DataPack, LLMCall, Thesis, Verdict


def _walk(node):
    if isinstance(node, dict):
        yield node
        for v in node.values():
            yield from _walk(v)
    elif isinstance(node, list):
        for v in node:
            yield from _walk(v)


@pytest.mark.parametrize("cls", [Thesis, Critique, Verdict, DataPack])
def test_schema_is_self_contained(cls):
    s = schema_for(cls)
    text = json.dumps(s)
    assert "$ref" not in text and "$defs" not in text
    for node in _walk(s):
        if node.get("type") == "object" and "properties" in node:
            assert node["required"] == list(node["properties"])
            assert node["additionalProperties"] is False


def test_schema_keeps_constraints_and_drops_titles():
    s = schema_for(Verdict)
    assert "title" not in s
    assert s["properties"]["verdict"]["enum"] == ["GO", "GO SMALLER", "NO-GO"]
    assert s["properties"]["stop_atr"]["minimum"] == 1.0 and s["properties"]["stop_atr"]["maximum"] == 3.0
    assert s["properties"]["horizon_days"]["type"] == "integer"
    assert "unpaid_risks" in s["required"]


def test_property_named_title_survives_and_nested_models_inline():
    class Inner(BaseModel):
        title: str
        n: Optional[int] = None

    class Outer(BaseModel):
        inner: Inner
        items: list[Inner] = []

    s = schema_for(Outer)
    assert s["properties"]["inner"]["properties"]["title"] == {"type": "string"}
    assert s["properties"]["items"]["items"]["required"] == ["title", "n"]
    assert {"type": "null"} in s["properties"]["inner"]["properties"]["n"]["anyOf"]
    assert "default" not in json.dumps(s)


def test_recursive_schema_rejected():
    class Node(BaseModel):
        child: Optional["Node"] = None

    with pytest.raises(ValueError, match="recursive"):
        schema_for(Node)


def test_error_kinds():
    call = LLMCall(role="r", backend="b", model="m")
    assert LLMError("x", call, "limit").kind == "limit"
    assert LLMError("x", call, "weird").kind == "other"
    e = BudgetExceeded("over", call)
    assert isinstance(e, LLMError) and e.kind == "budget" and e.call is call
