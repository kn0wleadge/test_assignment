"""Batch classifier orchestrating the LLM backend + segment cache.

Responsibilities (kept separate from the backend, which only does I/O):
- compute a stable content key per product (``name`` + ``description``);
- deduplicate keys and skip anything already cached (cost control);
- send the remaining unique products in batches of ``batch_size``;
- validate the response (length + allowed values) and, on any failure, apply a
  deterministic ``fallback`` segment so the pipeline never crashes on the LLM.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from collections.abc import Iterator

from src.domain.models import Product, Segment
from src.infrastructure.cache.segment_cache import SegmentCache
from src.infrastructure.llm.backend import LlmBackend, LlmError, classification_signals

logger = logging.getLogger(__name__)


def _content_key(product: Product) -> str:
    # Key over the full signal set (not just name/description): two items differing
    # in brand/rating/discount may classify differently, so they must not collapse.
    raw = json.dumps(classification_signals(product), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def _chunks(items: list[Product], size: int) -> Iterator[list[Product]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


class BatchClassifier:
    """``Classifier`` implementation: batching + caching + fallback."""

    def __init__(
        self,
        backend: LlmBackend,
        cache: SegmentCache,
        batch_size: int = 50,
        fallback: Segment = Segment.STANDARD,
        concurrency: int = 8,
    ) -> None:
        self._backend = backend
        self._cache = cache
        self._batch_size = batch_size
        self._fallback = fallback
        self._concurrency = max(1, concurrency)

    async def classify(self, products: list[Product]) -> list[Product]:
        keys = {product.id: _content_key(product) for product in products}

        # Unique, not-yet-cached products (dedup within this run too).
        pending: dict[str, Product] = {}
        for product in products:
            key = keys[product.id]
            if self._cache.get(key) is None and key not in pending:
                pending[key] = product

        # Classify batches concurrently, bounded by a semaphore so we hit the
        # LLM in parallel without exceeding its rate limits.
        batches = list(_chunks(list(pending.values()), self._batch_size))
        semaphore = asyncio.Semaphore(self._concurrency)

        async def run(batch: list[Product]) -> None:
            async with semaphore:
                await self._classify_batch_into_cache(batch)

        await asyncio.gather(*(run(batch) for batch in batches))

        return [
            product.model_copy(
                update={"segment": self._cache.get(keys[product.id]) or self._fallback}
            )
            for product in products
        ]

    async def _classify_batch_into_cache(self, batch: list[Product]) -> None:
        try:
            segments = await self._backend.classify_batch(batch)
            if len(segments) != len(batch):
                raise LlmError(f"expected {len(batch)} segments, got {len(segments)}")
            resolved = [Segment(segment) for segment in segments]
        except (LlmError, ValueError) as exc:
            logger.warning("LLM batch failed (%s); applying fallback segment", exc)
            resolved = [self._fallback] * len(batch)

        for product, segment in zip(batch, resolved, strict=True):
            self._cache.set(_content_key(product), segment)
