"""I1 — domain models. RED first: written before src/domain/models.py exists."""

from datetime import datetime

import pytest
from pydantic import ValidationError

from src.domain.models import Product, Segment


def _valid_kwargs(**overrides):
    base = {
        "id": "12345",
        "name": "Смартфон X",
        "price": 19999.0,
        "url": "https://www.wildberries.ru/catalog/12345/detail.aspx",
        "category": "Смартфоны",
        "collected_at": datetime(2026, 6, 25, 12, 0, 0),
    }
    base.update(overrides)
    return base


# ---------- Happy path ----------


def test_product_full_valid():
    p = Product(**_valid_kwargs(description="64GB", currency="RUB", segment=Segment.PREMIUM))
    assert p.id == "12345"
    assert p.price == 19999.0
    assert p.segment is Segment.PREMIUM


def test_product_defaults():
    p = Product(**_valid_kwargs())
    assert p.description == ""
    assert p.currency == "RUB"
    assert p.segment is None


def test_segment_has_exactly_three_values():
    assert {s.value for s in Segment} == {"Эконом", "Стандарт", "Премиум"}


# ---------- Edge cases ----------


def test_id_coerced_from_int():
    p = Product(**_valid_kwargs(id=12345))
    assert p.id == "12345"


def test_whitespace_stripped():
    p = Product(**_valid_kwargs(name="  Смартфон X  ", description="  desc  "))
    assert p.name == "Смартфон X"
    assert p.description == "desc"


def test_segment_assignment_after_construction():
    p = Product(**_valid_kwargs())
    p.segment = Segment.ECONOM
    assert p.segment is Segment.ECONOM


# ---------- Error cases ----------


@pytest.mark.parametrize("bad_price", [0, -1, -0.01])
def test_non_positive_price_rejected(bad_price):
    with pytest.raises(ValidationError):
        Product(**_valid_kwargs(price=bad_price))


def test_empty_name_rejected():
    with pytest.raises(ValidationError):
        Product(**_valid_kwargs(name="   "))


def test_unknown_segment_rejected_on_construction():
    with pytest.raises(ValidationError):
        Product(**_valid_kwargs(segment="premium"))


def test_unknown_segment_rejected_on_assignment():
    p = Product(**_valid_kwargs())
    with pytest.raises(ValidationError):
        p.segment = "luxury"
