"""Domain models — the single normalized schema for the whole pipeline.

Pure layer: no HTTP, no I/O. Strict Pydantic validation guarantees that
malformed marketplace data never propagates downstream.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Segment(StrEnum):
    """Price/consumer segment assigned by the LLM. Exactly three values."""

    ECONOM = "Эконом"
    STANDARD = "Стандарт"
    PREMIUM = "Премиум"


class Product(BaseModel):
    """Normalized marketplace product.

    `segment` is None until the LLM classification stage enriches it.
    """

    model_config = ConfigDict(str_strip_whitespace=True, validate_assignment=True)

    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    price: float = Field(gt=0)
    currency: str = "RUB"
    url: str = Field(min_length=1)
    category: str = Field(min_length=1)
    description: str = ""
    collected_at: datetime
    segment: Segment | None = None
    # WB category/subject id, used to filter out off-category search noise.
    subject_id: int | None = None
    # Holistic classification signals — segment is decided by the whole picture
    # (brand tier, discount depth, rating, review volume, seller, variety), not
    # by price alone. All optional: a missing signal simply isn't weighed.
    brand: str = ""
    supplier: str = ""
    rating: float | None = Field(default=None, ge=0)
    feedbacks: int | None = Field(default=None, ge=0)
    colors: list[str] = Field(default_factory=list)
    # Pre-discount price (RUB); the gap vs ``price`` signals discount depth.
    original_price: float | None = Field(default=None, gt=0)

    @field_validator("id", mode="before")
    @classmethod
    def _coerce_id_to_str(cls, value: object) -> object:
        # Wildberries returns the product id (nmId) as an integer.
        if isinstance(value, int):
            return str(value)
        return value


class CrmTask(BaseModel):
    """A task to be created in the CRM for a manager to work on."""

    model_config = ConfigDict(str_strip_whitespace=True)

    title: str = Field(min_length=1)
    description: str = Field(min_length=1)


@dataclass(frozen=True)
class CrmTaskResult:
    """Outcome of a CRM task-creation call (for logging / reporting)."""

    ok: bool
    task_id: str | None = None
    detail: str = ""


@dataclass(frozen=True)
class BrowserSession:
    """A primed browser anti-bot session for a marketplace.

    Captured by a real browser (which solves the JS challenge) and replayed by a
    fast HTTP client so the upstream WAF sees a trusted, cleared client instead of
    a cold bot. ``cookie`` is the serialized ``name=val; ...`` header value.
    """

    cookie: str
    user_agent: str = ""
