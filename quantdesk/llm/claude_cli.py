"""Claude backend: `claude -p` on the user's Claude plan (never API billing), structured output via --json-schema.

The slim flags (--tools "", --strict-mcp-config, --setting-sources "", --disable-slash-commands) keep each call
to about 1.1K tokens of overhead instead of ~150K of default context. The prompt goes on stdin (no argv limits),
the child runs in an empty temp dir, and the environment is scrubbed of API keys and of the variables that tell
Claude Code it is nested inside another session. `--bare` is never used: it needs an API key.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
from typing import Any

from quantdesk.llm.base import LLMError
from quantdesk.types import LLMCall

KEEP_ENV = {"CLAUDE_CODE_OAUTH_TOKEN", "CLAUDE_CONFIG_DIR"}       # plan auth and config location
DROP_PREFIXES = ("ANTHROPIC_", "CLAUDECODE", "CLAUDE_CODE_", "CLAUDE_AGENT_SDK")
DROP_NAMES = {"CLAUDE_PID", "CLAUDE_EFFORT", "AI_AGENT"}

AUTH_MARKERS = ("not logged in", "/login", "invalid api key", "oauth token", "authentication_error",
                "authentication failed", "unauthorized")
LIMIT_MARKERS = ("usage limit", "rate limit", "rate_limit", "hit your limit", "limit reached", "limit will reset",
                 "resets at", "too many requests", "quota", "session limit", "weekly limit", "out of extra usage")


def child_env(base: dict[str, str] | None = None) -> dict[str, str]:
    """A copy of the environment without API credentials or nested-session markers."""
    env = dict(os.environ if base is None else base)
    for k in list(env):
        if k in KEEP_ENV:
            continue
        if k in DROP_NAMES or k.startswith(DROP_PREFIXES):
            del env[k]
    return env


def classify(text: str) -> str:
    """Map CLI error text to an LLMError kind."""
    t = text.lower()
    if any(m in t for m in AUTH_MARKERS):
        return "auth"
    if any(m in t for m in LIMIT_MARKERS):
        return "limit"
    return "other"


class ClaudeCLI:
    name = "claude_cli"
    billed = False

    def __init__(self, binary: str | None = None, timeout: float = 300.0):
        self.binary = binary or os.environ.get("CLAUDE_BIN") or shutil.which("claude")
        self.timeout = timeout

    def args(self, model: str, system: str, schema: dict) -> list[str]:
        return [
            self.binary or "claude", "-p",
            "--model", model,
            "--tools", "",
            "--output-format", "json",
            "--no-session-persistence",
            "--system-prompt", system,
            "--json-schema", json.dumps(schema, separators=(",", ":")),
            "--strict-mcp-config",
            "--setting-sources", "",
            "--disable-slash-commands",
        ]

    def complete(self, role: str, model: str, system: str, prompt: str, schema: dict) -> tuple[Any, LLMCall]:
        """One structured call. Returns (structured_output, LLMCall); raises LLMError with the call attached."""
        call = LLMCall(role=role, backend=self.name, model=model, billed=False)
        if not self.binary:
            raise _fail(call, "other", "claude binary not found; install Claude Code or set CLAUDE_BIN")
        t0 = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="quantdesk-claude-") as cwd:
            try:
                proc = subprocess.run(self.args(model, system, schema), input=prompt, capture_output=True,
                                      text=True, cwd=cwd, env=child_env(), timeout=self.timeout)
            except subprocess.TimeoutExpired:
                call.seconds = round(time.monotonic() - t0, 3)
                raise _fail(call, "timeout", f"claude -p gave no reply within {self.timeout:.0f}s") from None
            except OSError as e:
                raise _fail(call, "other", f"could not start claude: {e}") from None
        call.seconds = round(time.monotonic() - t0, 3)
        return _parse(call, proc), call


def _parse(call: LLMCall, proc: subprocess.CompletedProcess) -> Any:
    out, err = (proc.stdout or "").strip(), (proc.stderr or "").strip()
    try:
        data = json.loads(out)
        if not isinstance(data, dict):
            raise ValueError
    except ValueError:
        text = f"{err} {out}".strip() or f"exit code {proc.returncode}"
        raise _fail(call, classify(text), f"claude -p failed: {text[:500]}") from None
    _account(call, data)
    subtype = str(data.get("subtype", ""))
    if data.get("is_error") or proc.returncode != 0 or (subtype and subtype != "success"):
        text = " ".join(str(x) for x in (data.get("result"), subtype, data.get("api_error_status"), err) if x)
        if "structured_output" in subtype:
            kind = "invalid"
        elif str(data.get("api_error_status")) == "429":
            kind = "limit"
        else:
            kind = classify(text)
        raise _fail(call, kind, f"claude -p error: {text[:500]}")
    if data.get("structured_output") is not None:
        return data["structured_output"]
    try:
        return json.loads(data.get("result") or "")
    except ValueError:
        raise _fail(call, "invalid", f"no structured_output in reply: {str(data.get('result'))[:200]!r}") from None


def _account(call: LLMCall, data: dict) -> None:
    """Tokens from `usage` (input includes cache writes and reads); notional USD from `total_cost_usd`."""
    u = data.get("usage") or {}
    cached = int(u.get("cache_read_input_tokens") or 0)
    call.input_tokens = int(u.get("input_tokens") or 0) + int(u.get("cache_creation_input_tokens") or 0) + cached
    call.output_tokens = int(u.get("output_tokens") or 0)
    call.cached_tokens = cached
    call.usd = float(data.get("total_cost_usd") or 0.0)
    models = list(data.get("modelUsage") or {})
    if len(models) == 1:
        call.model = models[0]


def _fail(call: LLMCall, kind: str, msg: str) -> LLMError:
    call.ok = False
    call.error = f"{kind}: {msg}"
    return LLMError(msg, call, kind)
