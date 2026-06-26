"""I5 — CRM task builder (pure selection logic). RED first."""

from datetime import datetime

from src.domain.models import Segment
from src.domain.task_builder import build_crm_tasks
from tests.test_llm_classifier import _product  # reuse the product factory

FIXED_NOW = datetime(2026, 6, 25, 12, 0, 0)


def _p(pid, price, segment, name=None):
    product = _product(pid, name=name or f"P{pid}", price=price)
    return product.model_copy(update={"segment": segment})


def test_builds_exactly_two_tasks():
    products = [_p(1, 100, Segment.ECONOM), _p(2, 9000, Segment.PREMIUM)]
    tasks = build_crm_tasks(products, top_n=5)
    assert len(tasks) == 2


def test_premium_task_has_top_5_most_expensive_descending():
    products = [_p(i, price=i * 1000, segment=Segment.PREMIUM) for i in range(1, 8)]
    tasks = build_crm_tasks(products, top_n=5)
    premium = tasks[0]

    assert "Премиум" in premium.title
    # Most expensive first: 7000, 6000, 5000, 4000, 3000 (ids 7..3)
    assert premium.description.index("7000") < premium.description.index("6000")
    assert "1000" not in premium.description  # cheapest two excluded


def test_econom_task_has_top_5_cheapest_ascending():
    products = [_p(i, price=i * 1000, segment=Segment.ECONOM) for i in range(1, 8)]
    tasks = build_crm_tasks(products, top_n=5)
    econom = tasks[1]

    assert "Эконом" in econom.title
    # Cheapest first: 1000 .. 5000; 6000 and 7000 excluded
    assert econom.description.index("1000") < econom.description.index("2000")
    assert "7000" not in econom.description


def test_description_contains_url_and_price():
    products = [_p(1, price=12345, segment=Segment.PREMIUM, name="Phone X")]
    tasks = build_crm_tasks(products, top_n=5)
    premium = tasks[0]

    assert "Phone X" in premium.description
    assert "https://wb.ru/1" in premium.description
    assert "12345" in premium.description


def test_dedupes_variants_by_name_and_price_in_top_list():
    # Same product re-listed under different ids (same name AND price) must appear
    # once in the CRM list; a same-name item at a different price is a real offer.
    products = [
        _p(1, price=9000, segment=Segment.PREMIUM, name="Laptop X"),
        _p(2, price=9000, segment=Segment.PREMIUM, name="Laptop X"),  # variant dup of #1
        _p(3, price=8000, segment=Segment.PREMIUM, name="Laptop X"),  # same name, other price
        _p(4, price=7000, segment=Segment.PREMIUM, name="Laptop Y"),
    ]
    premium = build_crm_tasks(products, top_n=5)[0]

    # Three distinct offers listed (9000/X, 8000/X, 7000/Y); the 2nd 9000/X dropped.
    assert premium.description.count("Laptop X") == 2
    assert premium.description.count("Laptop Y") == 1
    lines = [ln for ln in premium.description.splitlines() if "—" in ln]
    assert len(lines) == 3


def test_handles_empty_segment_gracefully():
    products = [_p(1, price=100, segment=Segment.STANDARD)]  # no premium, no econom
    tasks = build_crm_tasks(products, top_n=5)

    assert len(tasks) == 2
    assert all(task.description for task in tasks)  # still non-empty (placeholder text)
