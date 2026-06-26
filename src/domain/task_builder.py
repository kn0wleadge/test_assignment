"""Pure business logic: turn classified products into the two CRM tasks.

The task definitions (per the spec):
  1. Top-N most expensive products in the ``Премиум`` segment.
  2. Top-N cheapest products in the ``Эконом`` segment.

Kept free of any infrastructure so the selection rules are trivially testable.
"""

from __future__ import annotations

from src.domain.models import CrmTask, Product, Segment


def _dedupe_variants(products: list[Product]) -> list[Product]:
    """Drop re-listings of the same product (same name AND price), keeping the
    first in the given order. Colour/SKU variants share name+price under different
    nmIds and would otherwise crowd the top-N list with effectively one product."""
    seen: set[tuple[str, float]] = set()
    unique: list[Product] = []
    for product in products:
        key = (product.name, product.price)
        if key not in seen:
            seen.add(key)
            unique.append(product)
    return unique


def _format_lines(products: list[Product]) -> str:
    if not products:
        return "Нет товаров в данном сегменте."
    return "\n".join(
        f"{index}. {product.name} — {product.price:.2f} {product.currency} — {product.url}"
        for index, product in enumerate(products, start=1)
    )


def build_crm_tasks(products: list[Product], top_n: int = 5) -> list[CrmTask]:
    """Build the premium and econom CRM tasks from classified products."""
    # Dedupe variants AFTER sorting (keep the best-ranked of each variant group)
    # and BEFORE taking top-N (so duplicates don't eat the N slots).
    premium = _dedupe_variants(
        sorted(
            (p for p in products if p.segment is Segment.PREMIUM),
            key=lambda p: p.price,
            reverse=True,
        )
    )[:top_n]
    econom = _dedupe_variants(
        sorted(
            (p for p in products if p.segment is Segment.ECONOM),
            key=lambda p: p.price,
        )
    )[:top_n]

    premium_task = CrmTask(
        title=f"Топ-{top_n} самых дорогих товаров (Премиум)",
        description="Проработать дорогие позиции сегмента Премиум:\n" + _format_lines(premium),
    )
    econom_task = CrmTask(
        title=f"Топ-{top_n} самых дешёвых товаров (Эконом)",
        description="Проработать дешёвые позиции сегмента Эконом:\n" + _format_lines(econom),
    )
    return [premium_task, econom_task]
