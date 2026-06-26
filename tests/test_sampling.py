"""Sampling strategies — pure logic, fully offline.

naive (cheapest-first, early stop), representative (quota ∝ price-band population),
denoised (representative + IQR outlier trimming).
"""

from datetime import datetime

from src.domain.models import Product
from src.infrastructure.sampling.strategies import (
    DenoisedSampling,
    NaiveSampling,
    RepresentativeSampling,
    build_sampling,
    downsample_evenly,
    proportional_limits,
)

NOW = datetime(2026, 6, 25, 12, 0, 0)


def _p(pid: str, price: float) -> Product:
    return Product(
        id=pid, name=f"item {pid}", price=price, url=f"u/{pid}", category="C", collected_at=NOW
    )


# ---------- proportional_limits ----------


def test_proportional_limits_splits_by_population():
    ranges = [(0, 100, 100), (100, 200, 300)]  # 25% / 75%
    assert proportional_limits(ranges, 100) == [25, 75]


def test_proportional_limits_handles_unknown_totals_as_even_split():
    ranges = [(0, 100, None), (100, 200, None)]
    limits = proportional_limits(ranges, 100)
    assert sum(limits) >= 100 and all(n > 0 for n in limits)


def test_proportional_limits_gives_every_band_at_least_one():
    # tiny expensive band must still contribute (so premium is represented)
    ranges = [(0, 100, 9999), (100, 200, 1)]
    limits = proportional_limits(ranges, 100)
    assert limits[1] >= 1


def test_downsample_evenly_preserves_span():
    items = [_p(str(i), float(i + 1)) for i in range(10)]
    out = downsample_evenly(items, 5)
    ids = [int(p.id) for p in out]
    assert len(out) == 5
    assert ids[0] == 0 and ids[-1] >= 8  # keeps the expensive tail, not just the head


def test_downsample_evenly_passthrough_when_small():
    items = [_p(str(i), float(i + 1)) for i in range(3)]
    assert downsample_evenly(items, 5) == items


# ---------- naive ----------


def test_naive_is_cheapest_first_early_stop():
    s = NaiveSampling()
    assert s.needs_full_partition() is False
    assert s.stop_early() is True
    assert s.effective_target(1000) == 1000
    ranges = [(0, 100, 50), (100, 200, 50)]
    assert s.range_limits(ranges, 1000) == [1000, 1000]  # each range may supply all


def test_naive_finalize_truncates():
    s = NaiveSampling()
    prods = [_p(str(i), 100 + i) for i in range(5)]
    assert len(s.finalize(prods, 3)) == 3


# ---------- representative ----------


def test_representative_spreads_and_partitions():
    s = RepresentativeSampling()
    assert s.needs_full_partition() is True
    assert s.stop_early() is False
    ranges = [(0, 100, 200), (100, 200, 800)]  # 20% / 80%
    assert s.range_limits(ranges, 100) == [20, 80]


# ---------- denoised ----------


def test_denoised_overfetches():
    s = DenoisedSampling()
    assert s.needs_full_partition() is True
    assert s.effective_target(1000) > 1000  # over-fetch to survive trimming


def test_denoised_finalize_trims_price_outliers():
    s = DenoisedSampling()
    # tight cluster around 100 + one extreme outlier
    prods = [_p(str(i), 100 + i) for i in range(20)] + [_p("out", 1_000_000)]
    result = s.finalize(prods, target=100)
    prices = [p.price for p in result]
    assert 1_000_000 not in prices  # outlier removed
    assert len(result) == 20


# ---------- factory ----------


def test_build_sampling_selects_by_name():
    assert isinstance(build_sampling("naive"), NaiveSampling)
    assert isinstance(build_sampling("representative"), RepresentativeSampling)
    assert isinstance(build_sampling("denoised"), DenoisedSampling)
    assert isinstance(build_sampling("unknown"), NaiveSampling)  # safe default
