"""I4 — LLM batch classifier. RED first.

Backends are mocked/spied; no real Anthropic calls. Verifies batching, caching,
deduplication and graceful fallback.
"""

import asyncio
import json
from datetime import datetime

import pytest

from src.domain.models import Product, Segment
from src.infrastructure.cache.segment_cache import InMemorySegmentCache
from src.infrastructure.llm.backend import (
    AnthropicBackend,
    LlmError,
    MockLlmBackend,
    build_user_prompt,
)
from src.infrastructure.llm.classifier import BatchClassifier

FIXED_NOW = datetime(2026, 6, 25, 12, 0, 0)


def _product(pid, name="Phone", price=10000.0, description="", **attrs):
    return Product(
        id=str(pid),
        name=name,
        price=price,
        url=f"https://wb.ru/{pid}",
        category="Смартфоны",
        description=description,
        collected_at=FIXED_NOW,
        **attrs,
    )


class SpyBackend:
    """Records each batch it receives; configurable response/failure."""

    def __init__(self, response=None, raise_error=False, wrong_length=False):
        self.calls: list[list[Product]] = []
        self._response = response
        self._raise = raise_error
        self._wrong_length = wrong_length

    async def classify_batch(self, products: list[Product]) -> list[Segment]:
        self.calls.append(list(products))
        if self._raise:
            raise LlmError("backend down")
        if self._wrong_length:
            return [Segment.STANDARD]
        if self._response is not None:
            return list(self._response)
        return [Segment.PREMIUM for _ in products]


# ---------- Happy path ----------


async def test_assigns_segment_to_all_products():
    backend = SpyBackend()
    classifier = BatchClassifier(backend, InMemorySegmentCache(), batch_size=10)

    result = await classifier.classify([_product(1), _product(2)])

    assert [p.segment for p in result] == [Segment.PREMIUM, Segment.PREMIUM]
    assert [p.id for p in result] == ["1", "2"]  # order preserved


# ---------- Edge: batching ----------


async def test_respects_batch_size():
    backend = SpyBackend()
    classifier = BatchClassifier(backend, InMemorySegmentCache(), batch_size=2)

    await classifier.classify([_product(i, name=f"Phone {i}") for i in range(5)])

    # order-independent (batches may run concurrently): 5 distinct items -> 2+2+1
    assert sorted(len(c) for c in backend.calls) == [1, 2, 2]


# ---------- Edge: concurrency ----------


class ConcurrencyProbe:
    """Backend that proves batches run in parallel and capped at `concurrency`.

    Each call increments an active counter; once `gate_at` calls are active
    simultaneously the gate opens and they proceed. With a semaphore limit equal
    to `gate_at`, `max_active` settles at exactly the limit — proving both that
    work runs in parallel (> 1) and that it is capped (not unbounded).
    """

    def __init__(self, gate_at: int):
        self.active = 0
        self.max_active = 0
        self._gate_at = gate_at
        self._gate = asyncio.Event()

    async def classify_batch(self, products):
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        if self.active >= self._gate_at:
            self._gate.set()
        await self._gate.wait()
        self.active -= 1
        return [Segment.PREMIUM for _ in products]


async def test_batches_run_in_parallel_and_capped_at_concurrency():
    probe = ConcurrencyProbe(gate_at=2)
    classifier = BatchClassifier(probe, InMemorySegmentCache(), batch_size=1, concurrency=2)
    products = [_product(i, name=f"P{i}") for i in range(5)]  # 5 distinct -> 5 batches

    result = await classifier.classify(products)

    assert probe.max_active == 2  # parallel (>1) AND capped at the limit (not >2)
    assert all(p.segment is Segment.PREMIUM for p in result)


# ---------- Edge: caching ----------


async def test_second_run_is_fully_cached():
    backend = SpyBackend()
    cache = InMemorySegmentCache()
    classifier = BatchClassifier(backend, cache, batch_size=10)
    products = [_product(1), _product(2)]

    await classifier.classify(products)
    backend.calls.clear()
    await classifier.classify(products)

    assert backend.calls == []  # nothing re-sent to the LLM


async def test_identical_products_queried_once():
    backend = SpyBackend()
    classifier = BatchClassifier(backend, InMemorySegmentCache(), batch_size=10)

    # Same significant attributes => same cache key => one LLM item.
    result = await classifier.classify([_product(1, name="X"), _product(2, name="X")])

    assert len(backend.calls) == 1
    assert len(backend.calls[0]) == 1
    assert all(p.segment is Segment.PREMIUM for p in result)


async def test_cache_key_distinguishes_by_attributes():
    # Same name+description but a different brand must NOT be deduplicated — the
    # brand is part of the holistic signal and may change the segment.
    backend = SpyBackend()
    classifier = BatchClassifier(backend, InMemorySegmentCache(), batch_size=10)

    await classifier.classify(
        [_product(1, name="Bag", brand="NoName"), _product(2, name="Bag", brand="Gucci")]
    )

    assert len(backend.calls[0]) == 2  # both sent, not collapsed to one


# ---------- Holistic prompt ----------


def test_prompt_includes_holistic_attributes():
    prompt = build_user_prompt(
        [
            _product(
                1,
                name="Джинсы",
                price=9900,
                brand="Levi's",
                supplier="ООО Джинсы",
                rating=4.7,
                feedbacks=1234,
                colors=["синий"],
                original_price=14900,
            )
        ]
    )
    for token in ("Levi's", "ООО Джинсы", "4.7", "1234", "синий", "9900", "14900"):
        assert token in prompt


# ---------- Error: fallback ----------


async def test_fallback_when_backend_raises():
    backend = SpyBackend(raise_error=True)
    classifier = BatchClassifier(
        backend, InMemorySegmentCache(), batch_size=10, fallback=Segment.STANDARD
    )

    result = await classifier.classify([_product(1), _product(2)])

    assert all(p.segment is Segment.STANDARD for p in result)  # no crash


async def test_fallback_on_length_mismatch():
    backend = SpyBackend(wrong_length=True)
    classifier = BatchClassifier(backend, InMemorySegmentCache(), batch_size=10)

    result = await classifier.classify([_product(1), _product(2)])

    assert all(p.segment is Segment.STANDARD for p in result)


# ---------- MockLlmBackend (price-based, deterministic) ----------


async def test_mock_backend_segments_by_price():
    backend = MockLlmBackend(econom_below=15000, premium_above=50000)
    classifier = BatchClassifier(backend, InMemorySegmentCache(), batch_size=10)

    result = await classifier.classify(
        [
            _product(1, name="Cheap", price=5000),
            _product(2, name="Mid", price=30000),
            _product(3, name="Lux", price=80000),
        ]
    )

    assert [p.segment for p in result] == [
        Segment.ECONOM,
        Segment.STANDARD,
        Segment.PREMIUM,
    ]


# ---------- AnthropicBackend (parsing, mocked client) ----------


class _FakeMessages:
    def __init__(self, text):
        self._text = text
        self.last_kwargs = None

    async def create(self, **kwargs):
        self.last_kwargs = kwargs

        class _Block:
            text = self._text

        class _Resp:
            content = [_Block()]

        return _Resp()


class _FakeClient:
    def __init__(self, text):
        self.messages = _FakeMessages(text)


async def test_anthropic_backend_parses_segment_array():
    payload = json.dumps(["Эконом", "Премиум"])
    client = _FakeClient(payload)
    backend = AnthropicBackend(client=client, model="claude-test")

    segments = await backend.classify_batch([_product(1), _product(2)])

    assert segments == [Segment.ECONOM, Segment.PREMIUM]


async def test_anthropic_backend_raises_llmerror_on_bad_json():
    backend = AnthropicBackend(client=_FakeClient("not json"), model="claude-test")
    with pytest.raises(LlmError):
        await backend.classify_batch([_product(1)])


async def test_anthropic_backend_recovers_object_wrapped_segments():
    # Weak models (e.g. Groq llama-3.1-8b) sometimes emit invalid JSON like
    # [{"Эконом"}, {"Премиум"}] — recover the segments in order instead of failing.
    client = _FakeClient('[{"Эконом"}, {"Премиум"}, {"Стандарт"}]')
    backend = AnthropicBackend(client=client, model="claude-test")

    segments = await backend.classify_batch([_product(1), _product(2), _product(3)])

    assert segments == [Segment.ECONOM, Segment.PREMIUM, Segment.STANDARD]


async def test_anthropic_backend_recovers_segments_from_prose():
    client = _FakeClient('Вот результат: "Премиум", затем "Эконом".')
    backend = AnthropicBackend(client=client, model="claude-test")

    segments = await backend.classify_batch([_product(1), _product(2)])

    assert segments == [Segment.PREMIUM, Segment.ECONOM]
