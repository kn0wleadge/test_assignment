"""Sampling strategies (``SamplingStrategy`` implementations).

- **naive** — cheapest-first, early stop at target (fast, biased to cheap items).
- **representative** — quota per price band ∝ that band's share of the population,
  so the sample mirrors the category's real price distribution.
- **denoised** — representative, over-fetched, then statistical price outliers are
  trimmed (IQR fences) before cutting to target.

Pure logic (no I/O), so it is unit-tested directly and composed into the WB source.
"""

from __future__ import annotations

from src.domain.models import Product

_IQR_K = 1.5  # Tukey fence multiplier
_OVERFETCH = 1.2  # denoised collects extra so trimming still leaves ~target


def proportional_limits(ranges: list[tuple[int, int, int | None]], target: int) -> list[int]:
    """Per-range item budget ∝ each range's ``total``.

    Falls back to an even split when totals are unknown (so we never collect zero).
    """
    if not ranges:
        return []
    totals = [r[2] for r in ranges]
    n = len(ranges)
    if any(t is None for t in totals) or sum(t or 0 for t in totals) == 0:
        per = -(-target // n)  # ceil even split
        return [per] * n
    population = sum(totals)  # type: ignore[arg-type]
    # max(1, …): every band (incl. tiny expensive ones) contributes, so premium
    # items are present and the premium top-5 is meaningful.
    return [max(1, round(target * t / population)) for t in totals]  # type: ignore[operator]


def downsample_evenly(products: list[Product], target: int) -> list[Product]:
    """Pick ``target`` items evenly across the (price-ordered) list, keeping spread.

    Truncating the head would drop the expensive tail; an even stride preserves the
    whole price spectrum (and thus the segment mix).
    """
    if len(products) <= target:
        return products
    step = len(products) / target
    return [products[int(i * step)] for i in range(target)]


def _percentile(sorted_vals: list[float], q: float) -> float:
    idx = q * (len(sorted_vals) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] * (1 - (idx - lo)) + sorted_vals[hi] * (idx - lo)


def trim_price_outliers(products: list[Product]) -> list[Product]:
    """Drop price outliers using Tukey IQR fences (needs ≥4 points)."""
    if len(products) < 4:
        return list(products)
    prices = sorted(p.price for p in products)
    q1, q3 = _percentile(prices, 0.25), _percentile(prices, 0.75)
    iqr = q3 - q1
    low, high = q1 - _IQR_K * iqr, q3 + _IQR_K * iqr
    return [p for p in products if low <= p.price <= high]


class NaiveSampling:
    """Cheapest-first, stop as soon as target is reached."""

    def needs_full_partition(self) -> bool:
        return False

    def effective_target(self, target: int) -> int:
        return target

    def range_limits(self, ranges: list[tuple[int, int, int | None]], target: int) -> list[int]:
        return [target] * len(ranges)

    def stop_early(self) -> bool:
        return True

    def finalize(self, products: list[Product], target: int) -> list[Product]:
        return products[:target]


class RepresentativeSampling:
    """Quota per price band ∝ population — sample mirrors the real distribution."""

    def needs_full_partition(self) -> bool:
        return True

    def effective_target(self, target: int) -> int:
        return target

    def range_limits(self, ranges: list[tuple[int, int, int | None]], target: int) -> list[int]:
        return proportional_limits(ranges, target)

    def stop_early(self) -> bool:
        return False

    def finalize(self, products: list[Product], target: int) -> list[Product]:
        return downsample_evenly(products, target)


class DenoisedSampling(RepresentativeSampling):
    """Representative + over-fetch + IQR price-outlier trimming."""

    def effective_target(self, target: int) -> int:
        return int(target * _OVERFETCH) + 1

    def finalize(self, products: list[Product], target: int) -> list[Product]:
        return downsample_evenly(trim_price_outliers(products), target)


_REGISTRY = {
    "naive": NaiveSampling,
    "representative": RepresentativeSampling,
    "denoised": DenoisedSampling,
}


def build_sampling(name: str):
    """Resolve a strategy by name; unknown -> safe naive default."""
    return _REGISTRY.get(name, NaiveSampling)()
