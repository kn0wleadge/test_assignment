"""Reporting: segment distribution, human-readable summary, JSON persistence."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from src.application.pipeline import PipelineResult
from src.domain.models import Product, Segment

logger = logging.getLogger(__name__)


def segment_distribution(products: list[Product]) -> dict[str, int]:
    """Count products per segment (all three segments always present)."""
    counts = {segment.value: 0 for segment in Segment}
    for product in products:
        if product.segment is not None:
            counts[product.segment.value] += 1
    return counts


def format_report(result: PipelineResult) -> str:
    distribution = segment_distribution(result.products)
    lines = [
        "=== Отчёт о выполнении пайплайна ===",
        f"Цель сбора: {result.target}",
        f"Собрано и классифицировано: {len(result.products)}",
        "Распределение по сегментам:",
        *(f"  - {name}: {count}" for name, count in distribution.items()),
        "Задачи CRM:",
    ]
    for index, crm in enumerate(result.crm_results, start=1):
        if crm.ok:
            lines.append(f"  {index}. OK (task_id={crm.task_id})")
        else:
            lines.append(f"  {index}. ОШИБКА: {crm.detail}")
    return "\n".join(lines)


def write_products_json(products: list[Product], path: str | Path) -> None:
    """Persist enriched products as UTF-8 JSON (graceful-degradation checkpoint
    and the final enriched dataset both use this)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = [product.model_dump(mode="json") for product in products]
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("wrote %d products to %s", len(products), target)
