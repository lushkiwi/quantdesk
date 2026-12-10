"""Role -> backend routing with budget guard, pydantic validation (one corrective retry) and a ledger entry per attempt."""
from __future__ import annotations

from typing import TypeVar

from pydantic import BaseModel, ValidationError

from quantdesk.config import Settings
from quantdesk.llm.base import Backend, BudgetExceeded, LLMError, schema_for
from quantdesk.llm.claude_cli import ClaudeCLI
from quantdesk.llm.gemini_api import GeminiAPI
from quantdesk.llm.ledger import Ledger, start_of_today
from quantdesk.types import LLMCall

T = TypeVar("T", bound=BaseModel)

RETRY_NOTE = ("\n\n---\nYour previous reply was rejected:\n{error}\n"
              "Reply again with JSON that satisfies the schema exactly.")


class LLM:
    """`ask(role, system, prompt, schema_cls)` for the roles in `settings.roles`.

    Backends are built lazily with per-call timeouts (Gemini 180 s, Claude 300 s); pass `backends`
    ({"gemini_api": ..., "claude_cli": ...}) to substitute them, e.g. in tests.
    """

    def __init__(self, settings: Settings, ledger: Ledger, run_id: str, dry_run: bool = False,
                 backends: dict[str, Backend] | None = None,
                 gemini_timeout: float = 180.0, claude_timeout: float = 300.0):
        self.settings = settings
        self.ledger = ledger
        self.run_id = run_id
        self.dry_run = dry_run
        self._backends: dict[str, Backend] = dict(backends or {})
        self._timeouts = {"gemini_api": gemini_timeout, "claude_cli": claude_timeout}

    def backend(self, name: str) -> Backend:
        if name not in self._backends:
            if name == "gemini_api":
                self._backends[name] = GeminiAPI(timeout=self._timeouts[name])
            elif name == "claude_cli":
                self._backends[name] = ClaudeCLI(timeout=self._timeouts[name])
            else:
                raise ValueError(f"unknown backend {name!r}")
        return self._backends[name]

    def ask(self, role: str, system: str, prompt: str, schema_cls: type[T]) -> tuple[T | None, LLMCall]:
        """Validated reply for `role`, plus the LLMCall of the attempt that produced it.

        A reply that fails validation (or is not JSON) is retried once with the error appended to the prompt.
        Every attempt is written to the ledger; the returned call is the last attempt only.
        Raises BudgetExceeded before a billed call over budget, LLMError on any other failure.
        """
        if role not in self.settings.roles:
            raise ValueError(f"no backend configured for role {role!r}")
        cfg = self.settings.roles[role]
        if self.dry_run:
            return None, LLMCall(role=role, backend=cfg.backend, model=cfg.model, usd=0.0,
                                 billed=False, error="dry run")
        backend = self.backend(cfg.backend)
        schema = schema_for(schema_cls)
        text = prompt
        for attempt in (1, 2):
            if backend.billed:
                self._check_budget(role, cfg.backend, cfg.model, attempt)
            try:
                data, call = backend.complete(role, cfg.model, system, text, schema)
            except LLMError as e:
                self.ledger.record(e.call, self.run_id, attempt=attempt, kind=e.kind)
                if e.kind != "invalid" or attempt == 2:
                    raise
                text = prompt + RETRY_NOTE.format(error=str(e))
                continue
            try:
                obj = schema_cls.model_validate(data)
            except ValidationError as ve:
                call.ok, call.error = False, f"invalid: {_short(ve)}"
                self.ledger.record(call, self.run_id, attempt=attempt, kind="invalid")
                if attempt == 2:
                    raise LLMError(f"{role}: reply failed validation twice: {_short(ve)}", call, "invalid") from ve
                text = prompt + RETRY_NOTE.format(error=_short(ve))
                continue
            self.ledger.record(call, self.run_id, attempt=attempt)
            return obj, call
        raise AssertionError("unreachable")

    def _check_budget(self, role: str, backend: str, model: str, attempt: int) -> None:
        b = self.settings.budget
        run = self.ledger.spent_usd(run_id=self.run_id)
        day = self.ledger.spent_usd(since=start_of_today())
        if run >= b.max_usd_per_run or day >= b.max_usd_per_day:
            msg = (f"budget reached: run ${run:.4f} of ${b.max_usd_per_run:.2f}, "
                   f"today ${day:.4f} of ${b.max_usd_per_day:.2f}")
            call = LLMCall(role=role, backend=backend, model=model, usd=0.0, ok=False, error=f"budget: {msg}")
            self.ledger.record(call, self.run_id, attempt=attempt, kind="budget")
            raise BudgetExceeded(msg, call)


def _short(err: ValidationError) -> str:
    """Compact validation errors: `field.path: message` per line, inputs omitted."""
    lines = [f"{'.'.join(str(x) for x in e['loc']) or '(root)'}: {e['msg']}" for e in err.errors()]
    return "\n".join(lines[:20])
