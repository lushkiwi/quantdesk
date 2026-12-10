import json
import os
import subprocess

import pytest

from quantdesk.llm import claude_cli
from quantdesk.llm.base import LLMError
from quantdesk.llm.claude_cli import ClaudeCLI, child_env, classify

SCHEMA = {"type": "object", "properties": {"prime": {"type": "boolean"}}, "required": ["prime"]}
OK = {"type": "result", "subtype": "success", "is_error": False, "result": '{"prime":true}',
      "structured_output": {"prime": True}, "total_cost_usd": 0.01,
      "usage": {"input_tokens": 2, "cache_creation_input_tokens": 1100, "cache_read_input_tokens": 300,
                "output_tokens": 50},
      "modelUsage": {"claude-sonnet-5-5": {}}}


class FakeRun:
    def __init__(self, stdout="", stderr="", code=0, exc=None):
        self.stdout, self.stderr, self.code, self.exc = stdout, stderr, code, exc
        self.calls = []

    def __call__(self, args, **kw):
        self.calls.append((args, kw))
        kw_cwd = kw["cwd"]
        assert os.path.isdir(kw_cwd) and os.listdir(kw_cwd) == []
        if self.exc:
            raise self.exc
        return subprocess.CompletedProcess(args, self.code, self.stdout, self.stderr)


@pytest.fixture
def fake(monkeypatch):
    def install(**kw):
        f = FakeRun(**kw)
        monkeypatch.setattr(claude_cli.subprocess, "run", f)
        return f
    return install


def test_success_args_stdin_env(fake, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secret")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "tok")
    monkeypatch.setenv("CLAUDECODE", "1")
    monkeypatch.setenv("CLAUDE_CODE_ENTRYPOINT", "sdk")
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "plan-token")
    monkeypatch.setenv("QD_UNRELATED", "keep")
    f = fake(stdout=json.dumps(OK))
    b = ClaudeCLI(binary="/opt/claude", timeout=42)
    data, call = b.complete("critic", "sonnet", "SYS", "big prompt", SCHEMA)
    assert data == {"prime": True}
    args, kw = f.calls[0]
    assert args[:2] == ["/opt/claude", "-p"]
    for flag in ("--strict-mcp-config", "--disable-slash-commands", "--no-session-persistence"):
        assert flag in args
    assert "--bare" not in args
    assert args[args.index("--model") + 1] == "sonnet"
    assert args[args.index("--tools") + 1] == ""
    assert args[args.index("--setting-sources") + 1] == ""
    assert args[args.index("--output-format") + 1] == "json"
    assert args[args.index("--system-prompt") + 1] == "SYS"
    assert json.loads(args[args.index("--json-schema") + 1]) == SCHEMA
    assert "big prompt" not in args and kw["input"] == "big prompt"
    assert kw["timeout"] == 42
    env = kw["env"]
    for k in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT"):
        assert k not in env
    assert env["CLAUDE_CODE_OAUTH_TOKEN"] == "plan-token" and env["QD_UNRELATED"] == "keep"
    assert (call.input_tokens, call.cached_tokens, call.output_tokens) == (1402, 300, 50)
    assert call.usd == 0.01 and call.billed is False and call.ok
    assert call.model == "claude-sonnet-5-5" and call.backend == "claude_cli"


def test_child_env_drops_nested_session_markers():
    base = {"CLAUDE_CODE_SESSION_ID": "x", "CLAUDE_AGENT_SDK_VERSION": "1", "CLAUDE_PID": "9", "AI_AGENT": "y",
            "CLAUDE_CONFIG_DIR": "/c", "PATH": "/bin", "ANTHROPIC_BASE_URL": "http://proxy"}
    assert child_env(base) == {"CLAUDE_CONFIG_DIR": "/c", "PATH": "/bin"}


def test_binary_from_env(monkeypatch):
    monkeypatch.setenv("CLAUDE_BIN", "/custom/claude")
    assert ClaudeCLI().binary == "/custom/claude"
    assert ClaudeCLI(binary="/x").binary == "/x"


def test_missing_binary(monkeypatch):
    monkeypatch.delenv("CLAUDE_BIN", raising=False)
    monkeypatch.setattr(claude_cli.shutil, "which", lambda name: None)
    with pytest.raises(LLMError, match="CLAUDE_BIN"):
        ClaudeCLI().complete("critic", "sonnet", "s", "p", SCHEMA)


@pytest.mark.parametrize("payload,code,kind", [
    ({**OK, "is_error": True, "subtype": "success", "result": "Claude AI usage limit reached|1764000000",
      "structured_output": None}, 1, "limit"),
    ({**OK, "is_error": True, "result": "You've hit your limit · resets 3pm", "structured_output": None}, 1, "limit"),
    ({**OK, "is_error": True, "result": "API Error", "api_error_status": 429, "structured_output": None}, 1, "limit"),
    ({**OK, "is_error": True, "result": "Not logged in · Please run /login", "structured_output": None}, 1, "auth"),
    ({**OK, "is_error": True, "subtype": "error_max_structured_output_retries", "structured_output": None}, 1,
     "invalid"),
    ({**OK, "is_error": True, "subtype": "error_during_execution", "result": "boom", "structured_output": None}, 1,
     "other"),
])
def test_error_classification(fake, payload, code, kind):
    fake(stdout=json.dumps(payload), code=code)
    with pytest.raises(LLMError) as ei:
        ClaudeCLI(binary="claude").complete("critic", "sonnet", "s", "p", SCHEMA)
    assert ei.value.kind == kind and not ei.value.call.ok


def test_plain_text_failure_classified(fake):
    fake(stdout="", stderr="Error: Not logged in. Please run /login", code=1)
    with pytest.raises(LLMError) as ei:
        ClaudeCLI(binary="claude").complete("critic", "sonnet", "s", "p", SCHEMA)
    assert ei.value.kind == "auth"


def test_timeout(fake):
    fake(exc=subprocess.TimeoutExpired(["claude"], 5))
    with pytest.raises(LLMError) as ei:
        ClaudeCLI(binary="claude", timeout=5).complete("critic", "sonnet", "s", "p", SCHEMA)
    assert ei.value.kind == "timeout"


def test_falls_back_to_result_text(fake):
    fake(stdout=json.dumps({**OK, "structured_output": None}))
    data, _ = ClaudeCLI(binary="claude").complete("critic", "sonnet", "s", "p", SCHEMA)
    assert data == {"prime": True}


def test_no_json_anywhere_is_invalid(fake):
    fake(stdout=json.dumps({**OK, "structured_output": None, "result": "I think yes"}))
    with pytest.raises(LLMError) as ei:
        ClaudeCLI(binary="claude").complete("critic", "sonnet", "s", "p", SCHEMA)
    assert ei.value.kind == "invalid"


def test_classify():
    assert classify("Rate limit exceeded") == "limit"
    assert classify("Invalid API key · Please run /login") == "auth"
    assert classify("segfault") == "other"
