import json

import httpx
import pytest

from quantdesk.llm.base import BudgetExceeded, LLMError
from quantdesk.llm.gemini_api import GeminiAPI

KEY = "test-key-123"
SCHEMA = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}
USAGE = {"promptTokenCount": 1000, "candidatesTokenCount": 100, "thoughtsTokenCount": 300,
         "cachedContentTokenCount": 200}


def _reply(text='{"ok": true}', finish="STOP", usage=USAGE):
    return {"candidates": [{"content": {"parts": [{"text": "thinking...", "thought": True}, {"text": text}]},
                            "finishReason": finish}], "usageMetadata": usage}


def _backend(handler, **kw):
    seen = []

    def wrapped(request):
        seen.append(request)
        return handler(request, len(seen))

    client = httpx.Client(transport=httpx.MockTransport(wrapped))
    sleeps = []
    b = GeminiAPI(api_key=KEY, client=client, sleep=sleeps.append, **kw)
    return b, seen, sleeps


def test_success_request_shape_and_cost():
    b, seen, _ = _backend(lambda r, n: httpx.Response(200, json=_reply()))
    data, call = b.complete("thesis", "gemini-4-hydrogen", "sys", "hello", SCHEMA)
    assert data == {"ok": True}
    req = seen[0]
    assert req.url.path.endswith("/models/gemini-4-hydrogen:generateContent")
    assert req.headers["x-goog-api-key"] == KEY
    body = json.loads(req.content)
    gc = body["generationConfig"]
    assert gc == {"responseMimeType": "application/json", "responseJsonSchema": SCHEMA}
    assert body["systemInstruction"]["parts"][0]["text"] == "sys"
    assert body["contents"][0]["parts"][0]["text"] == "hello"
    assert (call.input_tokens, call.output_tokens, call.cached_tokens) == (1000, 400, 200)
    assert call.usd == pytest.approx((1000 * 1.5 + 400 * 7.5) / 1e6)
    assert call.billed and call.ok and call.backend == "gemini_api"


def test_retries_429_and_503_then_succeeds():
    codes = iter([429, 503])
    b, seen, sleeps = _backend(lambda r, n: httpx.Response(next(codes, 200), json=_reply()))
    data, call = b.complete("thesis", "gemini-4-hydrogen", "s", "p", SCHEMA)
    assert data == {"ok": True} and len(seen) == 3 and len(sleeps) == 2


def test_gives_up_after_three_retries_with_limit():
    b, seen, _ = _backend(lambda r, n: httpx.Response(429, json={"error": {"message": "quota", "status": "RESOURCE_EXHAUSTED"}}))
    with pytest.raises(LLMError) as ei:
        b.complete("thesis", "gemini-4-hydrogen", "s", "p", SCHEMA)
    assert ei.value.kind == "limit" and len(seen) == 4


def test_402_is_budget_and_not_retried():
    b, seen, _ = _backend(lambda r, n: httpx.Response(402, json={"error": {"message": "prepaid credits depleted"}}))
    with pytest.raises(BudgetExceeded) as ei:
        b.complete("thesis", "gemini-4-hydrogen", "s", "p", SCHEMA)
    assert ei.value.kind == "budget" and len(seen) == 1 and not ei.value.call.ok


@pytest.mark.parametrize("code,kind", [(400, "other"), (403, "auth"), (401, "auth"), (404, "other")])
def test_4xx_never_retried(code, kind):
    b, seen, _ = _backend(lambda r, n: httpx.Response(code, json={"error": {"message": "nope"}}))
    with pytest.raises(LLMError) as ei:
        b.complete("thesis", "gemini-4-hydrogen", "s", "p", SCHEMA)
    assert ei.value.kind == kind and len(seen) == 1
    assert KEY not in str(ei.value) and KEY not in ei.value.call.error


def test_invalid_key_400_is_auth():
    b, _, _ = _backend(lambda r, n: httpx.Response(400, json={"error": {"message": "API key not valid.", "status": "INVALID_ARGUMENT"}}))
    with pytest.raises(LLMError) as ei:
        b.complete("thesis", "gemini-4-hydrogen", "s", "p", SCHEMA)
    assert ei.value.kind == "auth"


def test_timeout():
    def handler(r, n):
        raise httpx.ReadTimeout("slow", request=r)
    b, seen, _ = _backend(handler, timeout=5)
    with pytest.raises(LLMError) as ei:
        b.complete("thesis", "gemini-4-hydrogen", "s", "p", SCHEMA)
    assert ei.value.kind == "timeout" and len(seen) == 1


def test_non_json_text_is_invalid_but_still_costed():
    b, _, _ = _backend(lambda r, n: httpx.Response(200, json=_reply(text="sure! {ok")))
    with pytest.raises(LLMError) as ei:
        b.complete("thesis", "gemini-4-hydrogen", "s", "p", SCHEMA)
    assert ei.value.kind == "invalid" and ei.value.call.usd > 0 and not ei.value.call.ok


def test_max_tokens_is_invalid():
    b, _, _ = _backend(lambda r, n: httpx.Response(200, json=_reply(finish="MAX_TOKENS")))
    with pytest.raises(LLMError) as ei:
        b.complete("thesis", "gemini-4-hydrogen", "s", "p", SCHEMA)
    assert ei.value.kind == "invalid"


def test_missing_key_and_unknown_model_fail_before_any_request(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    b, seen, _ = _backend(lambda r, n: httpx.Response(200, json=_reply()))
    b._key = None
    with pytest.raises(LLMError) as ei:
        b.complete("thesis", "gemini-4-hydrogen", "s", "p", SCHEMA)
    assert ei.value.kind == "auth"
    b._key = KEY
    with pytest.raises(LLMError):
        b.complete("thesis", "gemini-unknown", "s", "p", SCHEMA)
    assert seen == []
