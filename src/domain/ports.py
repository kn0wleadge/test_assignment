"""Domain ports (interfaces) the application depends on.

Defined as ``typing.Protocol`` for structural typing: the application layer
depends on these abstractions, never on concrete infrastructure (DIP).
Concrete adapters live under ``src/infrastructure`` and are wired in ``main``.
"""

from __future__ import annotations

from typing import Protocol

from src.domain.models import BrowserSession, CrmTask, CrmTaskResult, Product


class SessionProvider(Protocol):
    """Supplies a primed browser anti-bot session for the marketplace source."""

    async def prime(self) -> BrowserSession:
        """Obtain (or refresh) a cleared browser session; never raises on failure.

        Implementations that cannot prime a session (e.g. browser unavailable)
        must return an empty :class:`BrowserSession` so the caller degrades to a
        plain client instead of crashing.
        """
        ...


class SamplingStrategy(Protocol):
    """Decides HOW a target number of products is drawn from price ranges.

    The collector plans price ranges (each with an item ``total``) and asks the
    strategy for a per-range item budget, whether to stop early at ``target``, and
    a final post-processing pass (e.g. outlier trimming).
    """

    def needs_full_partition(self) -> bool:
        """True if the whole price space must be split into bands (for spreading)."""
        ...

    def effective_target(self, target: int) -> int:
        """How many to actually collect before finalize (may over-fetch)."""
        ...

    def range_limits(self, ranges: list[tuple[int, int, int | None]], target: int) -> list[int]:
        """Per-range item budget, aligned with ``ranges``."""
        ...

    def stop_early(self) -> bool:
        """True if collection may stop as soon as ``target`` items are gathered."""
        ...

    def finalize(self, products: list[Product], target: int) -> list[Product]:
        """Post-process collected products down to the final set."""
        ...


class ProductSource(Protocol):
    """Collects normalized products from a marketplace."""

    async def collect(self, target: int) -> list[Product]:
        """Return up to ``target`` products; never raises on source failures.

        Implementations must degrade gracefully: on persistent upstream errors
        they return whatever was collected so far instead of propagating.
        """
        ...


class Classifier(Protocol):
    """Enriches products with a price/consumer ``segment`` via an LLM."""

    async def classify(self, products: list[Product]) -> list[Product]:
        """Return new products with ``segment`` populated, order preserved."""
        ...


class CrmClient(Protocol):
    """Creates tasks in an external CRM."""

    async def create_task(self, task: CrmTask) -> CrmTaskResult:
        """Create one task; returns a result instead of raising on failure."""
        ...
