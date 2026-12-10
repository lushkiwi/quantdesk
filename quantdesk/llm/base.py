"""Shared pieces of the model backends: the error type and the JSON schema both backends accept."""
from __future__ import annotations

import copy
from typing import Any, Protocol

from pydantic import BaseModel

from quantdesk.types import LLMCall

ERROR_KINDS = ("limit", "auth", "budget", "timeout", "invalid", "other")


class LLMError(Exception):
    """A failed model call. `.call` is the accounting record (ok=False); `.kind` is one of ERROR_KINDS."""

    def __init__(self, message: str, call: LLMCall, kind: str = "other"):
        super().__init__(message)
        if kind not in ERROR_KINDS:
            kind = "other"
        self.call = call
        self.kind = kind


class BudgetExceeded(LLMError):
    """Raised before a billed call when the run or day budget is used up, or the prepaid credit is gone."""

    def __init__(self, message: str, call: LLMCall):
        super().__init__(message, call, "budget")


# Annotations that carry no constraint and that some schema dialects reject (Gemini's OpenAPI subset).
_DROP = {"title", "default", "examples", "$schema"}


def schema_for(model_cls: type[BaseModel]) -> dict:
    """JSON schema for `model_cls` with every `$ref` inlined and `$defs` removed.

    Also drops titles/defaults and marks every property required with no extra keys, so both
    Gemini (`responseJsonSchema`) and `claude -p --json-schema` get one plain, self-contained schema.
    Requiring defaulted fields only asks the model to fill them (lists can be empty, Optionals null);
    pydantic still validates the reply against the real model.
    """
    raw = model_cls.model_json_schema()
    defs = raw.pop("$defs", {})
    return _clean(raw, defs, ())


def _clean(node: Any, defs: dict, seen: tuple[str, ...]) -> Any:
    if isinstance(node, list):
        return [_clean(x, defs, seen) for x in node]
    if not isinstance(node, dict):
        return node
    if "$ref" in node:
        name = node["$ref"].rsplit("/", 1)[-1]
        if name in seen:
            raise ValueError(f"recursive schema through {name!r} cannot be inlined")
        merged = {**copy.deepcopy(defs[name]), **{k: v for k, v in node.items() if k != "$ref"}}
        return _clean(merged, defs, seen + (name,))
    out: dict[str, Any] = {}
    for k, v in node.items():
        if k in _DROP:
            continue
        if k == "properties":
            out[k] = {name: _clean(sub, defs, seen) for name, sub in v.items()}
        else:
            out[k] = _clean(v, defs, seen)
    if out.get("type") == "object" and "properties" in out:
        out["required"] = list(out["properties"])
        out.setdefault("additionalProperties", False)
    return out


class Backend(Protocol):
    """What the router needs from a backend. `complete` returns the parsed JSON reply and its call record,
    or raises LLMError (whose `.call` still carries any tokens and money spent)."""

    name: str
    billed: bool

    def complete(self, role: str, model: str, system: str, prompt: str, schema: dict) -> tuple[Any, LLMCall]:
        ...
