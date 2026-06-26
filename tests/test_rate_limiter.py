"""AdaptiveRateLimiter — RED first.

Proactive per-IP pacing with AIMD: a minimum interval between requests that
multiplicatively *grows* when the upstream throttles (429/5xx) and additively
*shrinks* on sustained success. `sleep` and `clock` are injected so timing is
fully deterministic and the suite never actually waits.
"""

from src.infrastructure.http.rate_limiter import AdaptiveRateLimiter, RateLimitConfig


class FakeClock:
    """Monotonic-ish clock; advances when sleep is called or when a test bumps it."""

    def __init__(self, start: float = 1000.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t


class SleepSpy:
    """Records delays and advances the shared clock, mirroring real awaited sleep."""

    def __init__(self, clock: FakeClock) -> None:
        self._clock = clock
        self.delays: list[float] = []

    async def __call__(self, delay: float) -> None:
        self.delays.append(delay)
        self._clock.t += delay


def _limiter(sleep: SleepSpy, clock: FakeClock, **cfg) -> AdaptiveRateLimiter:
    config = RateLimitConfig(
        min_interval=2.0,
        max_interval=32.0,
        increase_factor=2.0,
        additive_decrease=1.0,
        **cfg,
    )
    return AdaptiveRateLimiter(config, sleep=sleep, clock=clock)


# ---------- Pacing ----------


async def test_first_acquire_does_not_wait():
    clock = FakeClock()
    sleep = SleepSpy(clock)
    limiter = _limiter(sleep, clock)

    await limiter.acquire()

    assert sleep.delays == []


async def test_subsequent_acquires_wait_min_interval():
    clock = FakeClock()
    sleep = SleepSpy(clock)
    limiter = _limiter(sleep, clock)

    await limiter.acquire()  # schedules next slot at +min_interval
    await limiter.acquire()
    await limiter.acquire()

    assert sleep.delays == [2.0, 2.0]


async def test_acquire_accounts_for_elapsed_real_time():
    clock = FakeClock()
    sleep = SleepSpy(clock)
    limiter = _limiter(sleep, clock)

    await limiter.acquire()
    clock.t += 5.0  # more than min_interval has already elapsed
    await limiter.acquire()

    assert sleep.delays == []  # slot already due, no waiting


# ---------- AIMD: multiplicative increase on throttle ----------


async def test_throttle_multiplicatively_increases_interval():
    clock = FakeClock()
    sleep = SleepSpy(clock)
    limiter = _limiter(sleep, clock)

    await limiter.acquire()
    limiter.record(429)  # 2 -> 4
    await limiter.acquire()
    limiter.record(429)  # 4 -> 8
    await limiter.acquire()

    assert sleep.delays == [4.0, 8.0]


async def test_server_errors_also_increase_interval():
    clock = FakeClock()
    sleep = SleepSpy(clock)
    limiter = _limiter(sleep, clock)

    await limiter.acquire()
    limiter.record(503)
    await limiter.acquire()

    assert sleep.delays == [4.0]


async def test_interval_is_capped_at_max():
    clock = FakeClock()
    sleep = SleepSpy(clock)
    limiter = _limiter(sleep, clock)

    for _ in range(10):
        limiter.record(429)  # would explode past max without the cap
    await limiter.acquire()  # first acquire: no wait
    await limiter.acquire()

    assert sleep.delays == [32.0]


# ---------- AIMD: additive decrease on success ----------


async def test_success_additively_decreases_interval():
    clock = FakeClock()
    sleep = SleepSpy(clock)
    limiter = _limiter(sleep, clock)

    limiter.record(429)  # 2 -> 4
    limiter.record(429)  # 4 -> 8
    limiter.record(200)  # 8 -> 7
    await limiter.acquire()
    await limiter.acquire()

    assert sleep.delays == [7.0]


async def test_success_never_drops_below_min_interval():
    clock = FakeClock()
    sleep = SleepSpy(clock)
    limiter = _limiter(sleep, clock)

    for _ in range(10):
        limiter.record(200)  # cannot go below min_interval
    await limiter.acquire()
    await limiter.acquire()

    assert sleep.delays == [2.0]


async def test_2xx_other_than_200_counts_as_success():
    clock = FakeClock()
    sleep = SleepSpy(clock)
    limiter = _limiter(sleep, clock)

    limiter.record(429)  # 2 -> 4
    limiter.record(204)  # 4 -> 3
    await limiter.acquire()
    await limiter.acquire()

    assert sleep.delays == [3.0]
