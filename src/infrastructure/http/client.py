"""Resilient async HTTP client.

A thin wrapper over ``httpx.AsyncClient`` that centralizes the cross-cutting
concerns required by the task: handling ``429 Too Many Requests``, retrying
transient failures (5xx, network errors) with exponential backoff + jitter,
and honoring the ``Retry-After`` header.

Design notes:
- ``sleep`` and ``rng`` are injected (DIP) so retry timing is fully
  deterministic under test and never blocks the suite.
- 4xx other than 429 are treated as permanent and not retried (fail fast).
"""

from __future__ import annotations

import asyncio
import logging
import random
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass

import httpx

from src.infrastructure.http.rate_limiter import AdaptiveRateLimiter

logger = logging.getLogger(__name__)

# Status codes that are worth retrying.
_RETRY_AFTER_STATUS = 429
_SERVER_ERROR_FLOOR = 500

JsonLike = dict | list

SleepFn = Callable[[float], Awaitable[None]]
RngFn = Callable[[], float]


class HttpClientError(Exception):
    """Raised when a request ultimately fails (after exhausting retries or on 4xx)."""


@dataclass(frozen=True)
class RetryConfig:
    """Exponential-backoff retry policy."""

    max_retries: int = 5
    base_delay: float = 1.0
    max_delay: float = 30.0
    backoff_factor: float = 2.0


class HttpClient:
    def __init__(
        self,
        client: httpx.AsyncClient,
        retry: RetryConfig | None = None,
        sleep: SleepFn = asyncio.sleep,
        rng: RngFn = random.random,
        rate_limiter: AdaptiveRateLimiter | None = None,
        network_errors: tuple[type[Exception], ...] = (httpx.TransportError,),
    ) -> None:
        self._client = client
        self._retry = retry or RetryConfig()
        self._sleep = sleep
        self._rng = rng
        # Optional proactive pacing (AIMD). When None, requests are not paced.
        self._rate_limiter = rate_limiter
        # Transport-level exceptions treated as retryable network failures. Lets a
        # non-httpx transport (e.g. curl_cffi) plug in without touching the loop.
        self._network_errors = network_errors

    async def get_json(
        self,
        url: str,
        params: Mapping[str, object] | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> JsonLike:
        """GET ``url`` and return parsed JSON, retrying transient failures."""
        return await self._request("GET", url, params=params, headers=headers)

    async def post_json(
        self,
        url: str,
        json: object | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> JsonLike:
        """POST ``json`` to ``url`` and return parsed JSON, retrying transient failures."""
        return await self._request("POST", url, json=json, headers=headers)

    async def _request(self, method: str, url: str, **kwargs: object) -> JsonLike:
        """Single retry/backoff loop shared by all HTTP verbs."""
        attempt = 0
        while True:
            retry_after: float | None = None
            error_label: str
            if self._rate_limiter is not None:
                await self._rate_limiter.acquire()
            try:
                response = await self._client.request(method, url, **kwargs)
            except self._network_errors as exc:
                error_label = f"network error: {exc!r}"
            else:
                if self._rate_limiter is not None:
                    self._rate_limiter.record(response.status_code)
                if self._is_success(response):
                    return response.json()
                if not self._is_retryable(response.status_code):
                    raise HttpClientError(
                        f"non-retryable response {response.status_code} for {url}"
                    )
                error_label = f"HTTP {response.status_code}"
                retry_after = self._parse_retry_after(response)

            if attempt >= self._retry.max_retries:
                raise HttpClientError(
                    f"request to {url} failed after {attempt} retries ({error_label})"
                )

            delay = retry_after if retry_after is not None else self._backoff(attempt)
            logger.warning(
                "request to %s failed (%s); retry %d/%d in %.2fs",
                url,
                error_label,
                attempt + 1,
                self._retry.max_retries,
                delay,
            )
            await self._sleep(delay)
            attempt += 1

    @staticmethod
    def _is_success(response: httpx.Response) -> bool:
        return 200 <= response.status_code < 300

    @staticmethod
    def _is_retryable(status_code: int) -> bool:
        return status_code == _RETRY_AFTER_STATUS or status_code >= _SERVER_ERROR_FLOOR

    @staticmethod
    def _parse_retry_after(response: httpx.Response) -> float | None:
        raw = response.headers.get("Retry-After")
        if raw is None:
            return None
        try:
            # Spec also allows an HTTP-date; we support the common delta-seconds form
            # and fall back to computed backoff otherwise.
            return float(raw)
        except ValueError:
            return None

    def _backoff(self, attempt: int) -> float:
        """Equal-jitter exponential backoff, capped at ``max_delay``."""
        full = min(
            self._retry.max_delay,
            self._retry.base_delay * (self._retry.backoff_factor**attempt),
        )
        half = full / 2
        return half + self._rng() * half
