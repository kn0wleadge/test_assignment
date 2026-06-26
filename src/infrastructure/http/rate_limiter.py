"""Adaptive per-IP request pacing (AIMD).

Marketplaces such as Wildberries enforce a strict per-IP rate limit on their
public search endpoint and return a header-less HTML ``429`` (no ``Retry-After``)
once it is tripped — after which the IP stays throttled for a long window. On a
single IP the only reliable lever is to *never trip it*: pace requests with a
minimum interval and adapt that interval to the upstream's mood.

Strategy — **AIMD** (Additive-Increase/Multiplicative-Decrease, applied to the
*interval*, i.e. the inverse of rate):

- on throttle (``429``/``5xx``): **multiplicatively grow** the interval (back off
  hard and fast), capped at ``max_interval``;
- on success (``2xx``): **additively shrink** the interval (probe for more speed
  cautiously), floored at ``min_interval``.

``sleep`` and ``clock`` are injected (DIP) so pacing is fully deterministic under
test and never actually blocks the suite.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

SleepFn = Callable[[float], Awaitable[None]]
ClockFn = Callable[[], float]

_SERVER_ERROR_FLOOR = 500


@dataclass(frozen=True)
class RateLimitConfig:
    """AIMD pacing policy (all intervals in seconds)."""

    min_interval: float = 0.0
    max_interval: float = 60.0
    increase_factor: float = 2.0
    additive_decrease: float = 1.0
    throttle_status: int = 429


class AdaptiveRateLimiter:
    """Paces outgoing requests with an AIMD-controlled minimum interval."""

    def __init__(
        self,
        config: RateLimitConfig,
        sleep: SleepFn = asyncio.sleep,
        clock: ClockFn = time.monotonic,
    ) -> None:
        self._config = config
        self._sleep = sleep
        self._clock = clock
        self._interval = config.min_interval
        # Clock time the previous request was sent; None => first is free.
        self._last_send: float | None = None

    @property
    def interval(self) -> float:
        return self._interval

    async def acquire(self) -> None:
        """Block until ``interval`` has elapsed since the previous request."""
        now = self._clock()
        if self._last_send is not None:
            wait = self._interval - (now - self._last_send)
            if wait > 0:
                await self._sleep(wait)
                now = self._clock()  # advanced by the real sleep
        self._last_send = now

    def record(self, status_code: int) -> None:
        """Adapt the interval based on the outcome of the last request."""
        if self._is_throttle(status_code):
            self._increase()
        elif 200 <= status_code < 300:
            self._decrease()

    def _is_throttle(self, status_code: int) -> bool:
        return status_code == self._config.throttle_status or status_code >= _SERVER_ERROR_FLOOR

    def _increase(self) -> None:
        grown = max(self._interval, self._config.min_interval) * self._config.increase_factor
        self._interval = min(self._config.max_interval, grown)

    def _decrease(self) -> None:
        shrunk = self._interval - self._config.additive_decrease
        self._interval = max(self._config.min_interval, shrunk)
