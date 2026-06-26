"""Segment cache: maps a product content-hash to its classified ``Segment``.

Caching is one of the two strategies the task asks for (alongside batching) to
keep the LLM stage cheap: identical/seen products are never re-sent.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Protocol

from src.domain.models import Segment

logger = logging.getLogger(__name__)


class SegmentCache(Protocol):
    """Key/value store of classification results."""

    def get(self, key: str) -> Segment | None: ...

    def set(self, key: str, segment: Segment) -> None: ...


class InMemorySegmentCache:
    """Process-local cache (used in tests and within a single run)."""

    def __init__(self) -> None:
        self._store: dict[str, Segment] = {}

    def get(self, key: str) -> Segment | None:
        return self._store.get(key)

    def set(self, key: str, segment: Segment) -> None:
        self._store[key] = segment


class FileSegmentCache:
    """JSON-file backed cache that persists classifications across runs."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._store: dict[str, Segment] = self._load()

    def _load(self) -> dict[str, Segment]:
        if not self._path.exists():
            return {}
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            return {key: Segment(value) for key, value in raw.items()}
        except (json.JSONDecodeError, ValueError) as exc:
            logger.warning("ignoring corrupt segment cache at %s (%s)", self._path, exc)
            return {}

    def get(self, key: str) -> Segment | None:
        return self._store.get(key)

    def set(self, key: str, segment: Segment) -> None:
        self._store[key] = segment
        self._flush()

    def _flush(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        serializable = {key: value.value for key, value in self._store.items()}
        self._path.write_text(
            json.dumps(serializable, ensure_ascii=False, indent=2), encoding="utf-8"
        )
