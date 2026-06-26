"""OpenAI-compatible LLM backend (Groq etc.). RED first; HTTP mocked via respx."""

import json
from datetime import datetime

import httpx
import pytest
import respx

from src.domain.models import Product, Segment
from src.infrastructure.http.client import HttpClient, RetryConfig
from src.infrastructure.llm.backend import LlmError, OpenAICompatBackend

FIXED_NOW = datetime(2026, 6, 25, 12, 0, 0)
BASE = "https://api.groq.com/openai/v1"
URL = f"{BASE}/chat/completions"


def _http() -> HttpClient:
    return HttpClient(
        httpx.AsyncClient(),
        retry=RetryConfig(max_retries=1),
        sleep=lambda _d: _noop(),
        rng=lambda: 0.5,
    )


async def _noop():
    return None


def _product(pid: int) -> Product:
    return Product(
        id=str(pid),
        name=f"P{pid}",
        price=1000.0,
        url=f"https://wb.ru/{pid}",
        category="C",
        collected_at=FIXED_NOW,
    )


def _completion(content: str) -> dict:
    return {"choices": [{"message": {"content": content}}]}


@respx.mock
async def test_parses_segments_from_completion():
    respx.post(URL).mock(
        return_value=httpx.Response(200, json=_completion(json.dumps(["Эконом", "Премиум"])))
    )
    backend = OpenAICompatBackend(
        _http(), base_url=BASE, api_key="gsk_x", model="llama-3.1-8b-instant"
    )

    segments = await backend.classify_batch([_product(1), _product(2)])

    assert segments == [Segment.ECONOM, Segment.PREMIUM]


@respx.mock
async def test_sends_bearer_auth_and_model():
    route = respx.post(URL).mock(return_value=httpx.Response(200, json=_completion('["Эконом"]')))
    backend = OpenAICompatBackend(_http(), base_url=BASE + "/", api_key="gsk_x", model="m1")

    await backend.classify_batch([_product(1)])

    request = route.calls.last.request
    assert request.headers["Authorization"] == "Bearer gsk_x"
    assert json.loads(request.content)["model"] == "m1"


@respx.mock
async def test_works_against_anthropic_claude_openai_compatible_endpoint():
    # Claude is reachable through the SAME OpenAI-compatible backend (DRY): point
    # base_url at Anthropic's OpenAI-compat endpoint and use a Claude model. No
    # separate code path. Verified here on mocked data (no real LLM call).
    anthropic_base = "https://api.anthropic.com/v1"
    route = respx.post(f"{anthropic_base}/chat/completions").mock(
        return_value=httpx.Response(200, json=_completion(json.dumps(["Премиум", "Эконом"])))
    )
    backend = OpenAICompatBackend(
        _http(), base_url=anthropic_base, api_key="sk-ant-test", model="claude-sonnet-4-6"
    )

    segments = await backend.classify_batch([_product(1), _product(2)])

    assert segments == [Segment.PREMIUM, Segment.ECONOM]
    request = route.calls.last.request
    assert request.headers["Authorization"] == "Bearer sk-ant-test"
    assert json.loads(request.content)["model"] == "claude-sonnet-4-6"


@respx.mock
async def test_unexpected_shape_raises_llmerror():
    respx.post(URL).mock(return_value=httpx.Response(200, json={"oops": 1}))
    backend = OpenAICompatBackend(_http(), base_url=BASE, api_key="x", model="m")

    with pytest.raises(LlmError):
        await backend.classify_batch([_product(1)])


@respx.mock
async def test_http_failure_raises_llmerror():
    respx.post(URL).mock(return_value=httpx.Response(500))
    backend = OpenAICompatBackend(_http(), base_url=BASE, api_key="x", model="m")

    with pytest.raises(LlmError):
        await backend.classify_batch([_product(1)])
