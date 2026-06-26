"""I2 — resilient async HTTP client. RED first.

External HTTP is mocked with respx; sleep and jitter are injected so retry
timing is deterministic and tests never actually wait.
"""

import json

import httpx
import pytest
import respx

from src.infrastructure.http.client import HttpClient, HttpClientError, RetryConfig

URL = "https://api.example.com/data"


class SleepSpy:
    """Records delays passed to an injected async sleep, without waiting."""

    def __init__(self) -> None:
        self.delays: list[float] = []

    async def __call__(self, delay: float) -> None:
        self.delays.append(delay)


def _build_client(sleep: SleepSpy, **retry_kwargs) -> HttpClient:
    retry = RetryConfig(base_delay=1.0, max_delay=30.0, backoff_factor=2.0, **retry_kwargs)
    # rng fixed to 0.5 => deterministic "equal jitter".
    return HttpClient(
        httpx.AsyncClient(),
        retry=retry,
        sleep=sleep,
        rng=lambda: 0.5,
    )


# ---------- Happy path ----------


@respx.mock
async def test_success_returns_json_without_sleeping():
    respx.get(URL).mock(return_value=httpx.Response(200, json={"ok": True}))
    sleep = SleepSpy()
    client = _build_client(sleep)

    result = await client.get_json(URL)

    assert result == {"ok": True}
    assert sleep.delays == []


# ---------- Edge cases (retry then succeed) ----------


@respx.mock
async def test_retries_on_429_then_succeeds():
    route = respx.get(URL).mock(
        side_effect=[
            httpx.Response(429),
            httpx.Response(200, json={"ok": 1}),
        ]
    )
    sleep = SleepSpy()
    client = _build_client(sleep)

    result = await client.get_json(URL)

    assert result == {"ok": 1}
    assert route.call_count == 2
    assert len(sleep.delays) == 1


@respx.mock
async def test_respects_retry_after_header():
    respx.get(URL).mock(
        side_effect=[
            httpx.Response(429, headers={"Retry-After": "7"}),
            httpx.Response(200, json={}),
        ]
    )
    sleep = SleepSpy()
    client = _build_client(sleep)

    await client.get_json(URL)

    assert sleep.delays == [7.0]


@respx.mock
async def test_malformed_retry_after_falls_back_to_backoff():
    respx.get(URL).mock(
        side_effect=[
            httpx.Response(429, headers={"Retry-After": "soon"}),
            httpx.Response(200, json={}),
        ]
    )
    sleep = SleepSpy()
    client = _build_client(sleep)

    await client.get_json(URL)

    # Unparseable header => computed backoff for attempt 0 (0.75 with rng=0.5).
    assert sleep.delays == [0.75]


@respx.mock
async def test_retries_on_500_then_succeeds():
    respx.get(URL).mock(side_effect=[httpx.Response(503), httpx.Response(200, json={"v": 2})])
    sleep = SleepSpy()
    client = _build_client(sleep)

    assert await client.get_json(URL) == {"v": 2}
    assert len(sleep.delays) == 1


@respx.mock
async def test_retries_on_network_error_then_succeeds():
    respx.get(URL).mock(
        side_effect=[httpx.ConnectError("boom"), httpx.Response(200, json={"v": 3})]
    )
    sleep = SleepSpy()
    client = _build_client(sleep)

    assert await client.get_json(URL) == {"v": 3}
    assert len(sleep.delays) == 1


@respx.mock
async def test_exponential_backoff_is_capped_and_grows():
    respx.get(URL).mock(return_value=httpx.Response(429))
    sleep = SleepSpy()
    client = _build_client(sleep, max_retries=6)

    with pytest.raises(HttpClientError):
        await client.get_json(URL)

    # equal jitter with rng=0.5 => delay = full/2 + 0.5*full/2 = 0.75*full
    # full backoff: 1,2,4,8,16, capped at 30 -> *0.75
    assert sleep.delays == [0.75, 1.5, 3.0, 6.0, 12.0, 22.5]


# ---------- Error cases ----------


@respx.mock
async def test_raises_after_exhausting_retries_on_429():
    route = respx.get(URL).mock(return_value=httpx.Response(429))
    sleep = SleepSpy()
    client = _build_client(sleep, max_retries=3)

    with pytest.raises(HttpClientError) as exc:
        await client.get_json(URL)

    assert route.call_count == 4  # initial + 3 retries
    assert len(sleep.delays) == 3
    assert "429" in str(exc.value)


@respx.mock
async def test_post_json_success_returns_parsed_body():
    route = respx.post(URL).mock(return_value=httpx.Response(200, json={"result": 1}))
    sleep = SleepSpy()
    client = _build_client(sleep)

    result = await client.post_json(URL, json={"a": 1})

    assert result == {"result": 1}
    assert json.loads(route.calls.last.request.content) == {"a": 1}


@respx.mock
async def test_post_json_retries_on_429():
    respx.post(URL).mock(side_effect=[httpx.Response(429), httpx.Response(200, json={"ok": True})])
    sleep = SleepSpy()
    client = _build_client(sleep)

    assert await client.post_json(URL, json={}) == {"ok": True}
    assert len(sleep.delays) == 1


@respx.mock
async def test_client_error_404_not_retried():
    route = respx.get(URL).mock(return_value=httpx.Response(404))
    sleep = SleepSpy()
    client = _build_client(sleep)

    with pytest.raises(HttpClientError):
        await client.get_json(URL)

    assert route.call_count == 1
    assert sleep.delays == []


# ---------- Rate limiter integration ----------


class RateLimiterSpy:
    """Stands in for AdaptiveRateLimiter to verify the client wires it correctly."""

    def __init__(self) -> None:
        self.acquired = 0
        self.recorded: list[int] = []

    async def acquire(self) -> None:
        self.acquired += 1

    def record(self, status_code: int) -> None:
        self.recorded.append(status_code)


@respx.mock
async def test_rate_limiter_paces_and_records_success():
    respx.get(URL).mock(return_value=httpx.Response(200, json={"ok": True}))
    sleep = SleepSpy()
    limiter = RateLimiterSpy()
    client = HttpClient(httpx.AsyncClient(), sleep=sleep, rng=lambda: 0.5, rate_limiter=limiter)

    await client.get_json(URL)

    assert limiter.acquired == 1  # paced before the request
    assert limiter.recorded == [200]  # outcome fed back for AIMD


@respx.mock
async def test_rate_limiter_acquired_each_attempt_and_records_each_response():
    respx.get(URL).mock(side_effect=[httpx.Response(429), httpx.Response(200, json={})])
    sleep = SleepSpy()
    limiter = RateLimiterSpy()
    client = HttpClient(httpx.AsyncClient(), sleep=sleep, rng=lambda: 0.5, rate_limiter=limiter)

    await client.get_json(URL)

    assert limiter.acquired == 2  # paced before every attempt, including the retry
    assert limiter.recorded == [429, 200]  # both outcomes drive the controller
