"""I4 — segment cache. RED first."""

from src.domain.models import Segment
from src.infrastructure.cache.segment_cache import (
    FileSegmentCache,
    InMemorySegmentCache,
)


def test_in_memory_get_miss_returns_none():
    cache = InMemorySegmentCache()
    assert cache.get("missing") is None


def test_in_memory_set_then_get():
    cache = InMemorySegmentCache()
    cache.set("k", Segment.PREMIUM)
    assert cache.get("k") is Segment.PREMIUM


def test_file_cache_persists_across_instances(tmp_path):
    path = tmp_path / "segments.json"
    cache = FileSegmentCache(path)
    cache.set("k", Segment.ECONOM)

    reopened = FileSegmentCache(path)
    assert reopened.get("k") is Segment.ECONOM


def test_file_cache_tolerates_missing_file(tmp_path):
    cache = FileSegmentCache(tmp_path / "does_not_exist.json")
    assert cache.get("anything") is None
