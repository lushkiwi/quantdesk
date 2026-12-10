"""Gemini REST backend: `generateContent` with a JSON schema enforced by the API, billed to the API key.

The schema goes in `generationConfig.responseJsonSchema` (full JSON Schema). The older `responseSchema`
field takes an OpenAPI subset and rejects `additionalProperties`, so it is not used. Gemini 4 ignores
temperature/top_p, so none are sent.
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Callable

import httpx

from quantdesk.llm import prices
from quantdesk.llm.base import BudgetExceeded, LLMError
from quantdesk.types import LLMCall

BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
RETRY_STATUS = {429, 500, 502, 503, 504}
AUTH_MARKERS = ("api_key_invalid", "api key not valid", "api key expired", "permission_denied")


class GeminiAPI:
    name = "gemini_api"
    billed = True

    def __init__(self, api_key: str | None = None, timeout: float = 180.0, base_url: str = BASE_URL,
                 client: httpx.Client | None = None, max_retries: int = 3,
                 sleep: Callable[[float], None] = time.sleep):
        self._key = api_key
        self.timeout = timeout
        self.base_url = base_url.rstrip("/")
        self._client = client
        self.max_retries = max_retries
        self._sleep = sleep

    def complete(self, role: str, model: str, system: str, prompt: str, schema: dict) -> tuple[Any, LLMCall]:
        """One structured call. Returns (parsed JSON, LLMCall); raises LLMError with the call attached."""
        call = LLMCall(role=role, backend=self.name, model=model, billed=True)
        key = self._key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise _fail(call, "auth", "GEMINI_API_KEY is not set")
        try:
            prices.price(model)  # unknown models fail before any money is spent
        except KeyError as e:
            raise _fail(call, "other", str(e)) from None
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"responseMimeType": "application/json", "responseJsonSchema": schema},
        }
        url = f"{self.base_url}/models/{model}:generateContent"
        t0 = time.monotonic()
        client = self._client or httpx.Client(timeout=self.timeout)
        try:
            resp = self._post(client, url, key, body, call, t0)
        finally:
            if self._client is None:
                client.close()
        call.seconds = round(time.monotonic() - t0, 3)
        try:
            data = resp.json()
        except ValueError:
            raise _fail(call, "other", f"HTTP {resp.status_code} with a non-JSON body") from None
        _account(call, model, data.get("usageMetadata") or {})
        return _parse(call, data), call

    def _post(self, client: httpx.Client, url: str, key: str, body: dict, call: LLMCall, t0: float) -> httpx.Response:
        headers = {"x-goog-api-key": key, "Content-Type": "application/json"}
        for attempt in range(self.max_retries + 1):
            try:
                resp = client.post(url, headers=headers, json=body, timeout=self.timeout)
            except httpx.TimeoutException:
                call.seconds = round(time.monotonic() - t0, 3)
                raise _fail(call, "timeout", f"no reply within {self.timeout:.0f}s") from None
            except httpx.TransportError as e:
                if attempt < self.max_retries:
                    self._sleep(_backoff(attempt))
                    continue
                raise _fail(call, "other", f"network error: {type(e).__name__}") from None
            if resp.status_code == 200:
                return resp
            if resp.status_code in RETRY_STATUS and attempt < self.max_retries:
                self._sleep(_backoff(attempt, resp))
                continue
            call.seconds = round(time.monotonic() - t0, 3)
            raise _http_error(call, resp)
        raise AssertionError("unreachable")


def _backoff(attempt: int, resp: httpx.Response | None = None) -> float:
    if resp is not None:
        ra = resp.headers.get("retry-after", "")
        if ra.replace(".", "", 1).isdigit():
            return min(float(ra), 60.0)
    return min(2.0 * 2 ** attempt, 30.0)


def _http_error(call: LLMCall, resp: httpx.Response) -> LLMError:
    code = resp.status_code
    detail = _error_message(resp)
    msg = f"Gemini HTTP {code}: {detail}"
    if code == 402:
        call.ok, call.error = False, f"budget: {msg}"
        return BudgetExceeded(f"Gemini prepaid credit is used up ({msg})", call)
    if code in (401, 403) or any(m in detail.lower() for m in AUTH_MARKERS):
        return _fail(call, "auth", msg)
    if code == 429:
        return _fail(call, "limit", msg)
    return _fail(call, "other", msg)


def _error_message(resp: httpx.Response) -> str:
    try:
        err = resp.json().get("error", {})
        text = f"{err.get('status', '')} {err.get('message', '')}".strip()
    except ValueError:
        text = resp.text
    return (text or resp.reason_phrase)[:500]


def _account(call: LLMCall, model: str, um: dict) -> None:
    """Fill tokens and cost from usageMetadata. promptTokenCount already includes cached tokens."""
    call.input_tokens = int(um.get("promptTokenCount", 0)) + int(um.get("toolUsePromptTokenCount", 0))
    thoughts = int(um.get("thoughtsTokenCount", 0))
    call.output_tokens = int(um.get("candidatesTokenCount", 0)) + thoughts
    call.cached_tokens = int(um.get("cachedContentTokenCount", 0))
    call.usd = round(prices.cost_usd(model, call.input_tokens, call.output_tokens), 6)


def _parse(call: LLMCall, data: dict) -> Any:
    cands = data.get("candidates") or []
    if not cands:
        reason = (data.get("promptFeedback") or {}).get("blockReason", "no candidates")
        raise _fail(call, "other", f"Gemini returned no answer ({reason})")
    cand = cands[0]
    finish = cand.get("finishReason", "")
    parts = (cand.get("content") or {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    if finish == "MAX_TOKENS":
        raise _fail(call, "invalid", "reply cut off at the output token limit")
    if finish not in ("", "STOP"):
        raise _fail(call, "other", f"Gemini stopped with finishReason={finish}")
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        raise _fail(call, "invalid", f"reply is not JSON ({e.msg}): {text[:200]!r}") from None


def _fail(call: LLMCall, kind: str, msg: str) -> LLMError:
    call.ok = False
    call.error = f"{kind}: {msg}"
    return LLMError(msg, call, kind)
