"""Pipeline orchestrator (application layer).

Depends only on domain ports (``ProductSource``, ``Classifier``, ``CrmClient``)
and the pure ``build_crm_tasks`` rule — never on concrete infrastructure. The
object graph is wired in ``src/main.py`` based on configuration.

Flow: collect -> classify -> persist enriched products -> create CRM tasks.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

from src.domain.models import CrmTaskResult, Product
from src.domain.ports import Classifier, CrmClient, ProductSource
from src.domain.task_builder import build_crm_tasks

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PipelineResult:
    target: int
    products: list[Product]
    crm_results: list[CrmTaskResult]


class Pipeline:
    def __init__(
        self,
        source: ProductSource,
        classifier: Classifier,
        crm: CrmClient,
        target: int,
        top_n: int = 5,
        on_products: Callable[[list[Product]], None] = lambda _products: None,
    ) -> None:
        self._source = source
        self._classifier = classifier
        self._crm = crm
        self._target = target
        self._top_n = top_n
        self._on_products = on_products

    async def run(self) -> PipelineResult:
        logger.info("pipeline: collecting up to %d products", self._target)
        products = await self._source.collect(self._target)
        logger.info("pipeline: collected %d products; classifying", len(products))

        classified = await self._classifier.classify(products)
        logger.info("pipeline: enriching %d products with a segment field", len(classified))
        for product in classified:
            logger.info(
                "  enriched id=%s segment=%s price=%.2f name=%s",
                product.id,
                product.segment.value if product.segment else "—",
                product.price,
                product.name[:60],
            )
        self._on_products(classified)

        tasks = build_crm_tasks(classified, top_n=self._top_n)
        results: list[CrmTaskResult] = []
        for task in tasks:
            result = await self._crm.create_task(task)
            results.append(result)
            logger.info("pipeline: CRM task %r -> ok=%s", task.title, result.ok)

        return PipelineResult(target=self._target, products=classified, crm_results=results)
