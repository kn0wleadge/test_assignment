"""I6 — pipeline orchestrator + report. RED first.

All ports are replaced by in-memory fakes: the pipeline is pure orchestration.
"""

from datetime import datetime

from src.application.pipeline import Pipeline, PipelineResult
from src.application.report import format_report, segment_distribution, write_products_json
from src.domain.models import CrmTaskResult, Product, Segment

FIXED_NOW = datetime(2026, 6, 25, 12, 0, 0)


def _product(pid, price):
    return Product(
        id=str(pid),
        name=f"Phone {pid}",
        price=price,
        url=f"https://wb.ru/{pid}",
        category="Смартфоны",
        collected_at=FIXED_NOW,
    )


class FakeSource:
    def __init__(self, products):
        self._products = products
        self.requested_target = None

    async def collect(self, target):
        self.requested_target = target
        return self._products


class FakeClassifier:
    async def classify(self, products):
        return [
            p.model_copy(update={"segment": Segment.PREMIUM if p.price >= 1000 else Segment.ECONOM})
            for p in products
        ]


class SpyCrm:
    def __init__(self, ok=True):
        self.tasks = []
        self._ok = ok

    async def create_task(self, task):
        self.tasks.append(task)
        return CrmTaskResult(ok=self._ok, task_id=str(len(self.tasks)) if self._ok else None)


def _pipeline(products, crm=None, sink=None):
    return Pipeline(
        source=FakeSource(products),
        classifier=FakeClassifier(),
        crm=crm or SpyCrm(),
        target=42,
        top_n=5,
        on_products=sink or (lambda _p: None),
    )


# ---------- Pipeline ----------


async def test_run_collects_classifies_and_creates_two_tasks():
    crm = SpyCrm()
    pipeline = _pipeline([_product(1, 500), _product(2, 5000)], crm=crm)

    result = await pipeline.run()

    assert isinstance(result, PipelineResult)
    assert len(result.products) == 2
    assert all(p.segment is not None for p in result.products)
    assert len(crm.tasks) == 2  # premium + econom
    assert len(result.crm_results) == 2


async def test_run_passes_effective_target_to_source():
    source_holder = _pipeline([_product(1, 500)])
    await source_holder.run()
    assert source_holder._source.requested_target == 42


async def test_run_persists_enriched_products():
    captured = []
    pipeline = _pipeline([_product(1, 500)], sink=lambda products: captured.append(products))

    await pipeline.run()

    assert captured and captured[0][0].segment is Segment.ECONOM


async def test_run_records_crm_failures_without_crashing():
    pipeline = _pipeline([_product(1, 5000)], crm=SpyCrm(ok=False))
    result = await pipeline.run()
    assert all(r.ok is False for r in result.crm_results)


# ---------- Report ----------


def test_segment_distribution_counts_all_segments():
    products = [
        _product(1, 100).model_copy(update={"segment": Segment.ECONOM}),
        _product(2, 9000).model_copy(update={"segment": Segment.PREMIUM}),
        _product(3, 9000).model_copy(update={"segment": Segment.PREMIUM}),
    ]
    dist = segment_distribution(products)
    assert dist == {"Эконом": 1, "Стандарт": 0, "Премиум": 2}


def test_format_report_includes_counts_and_task_outcomes():
    products = [_product(1, 9000).model_copy(update={"segment": Segment.PREMIUM})]
    result = PipelineResult(
        target=10,
        products=products,
        crm_results=[CrmTaskResult(ok=True, task_id="55"), CrmTaskResult(ok=False, detail="boom")],
    )
    report = format_report(result)

    assert "1" in report  # collected count
    assert "Премиум" in report
    assert "55" in report  # created task id
    assert "boom" in report  # failure detail


def test_write_products_json_roundtrip(tmp_path):
    products = [_product(1, 9000).model_copy(update={"segment": Segment.PREMIUM})]
    path = tmp_path / "out.json"

    write_products_json(products, path)

    import json

    data = json.loads(path.read_text(encoding="utf-8"))
    assert data[0]["id"] == "1"
    assert data[0]["segment"] == "Премиум"
