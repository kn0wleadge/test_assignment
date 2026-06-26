"""LLM backends: the low-level "batch of products -> list of segments" port.

Two implementations:
- ``AnthropicBackend``: real Claude call. A whole batch of products is sent in a
  single prompt and the model replies with a JSON array of segments (one per
  product, same order) — this is the batching that keeps cost/latency low.
- ``MockLlmBackend``: deterministic, price-threshold based. Used for offline
  runs / CI (``MOCK_LLM=true``) and as a coherent demo (premium == expensive).
"""

from __future__ import annotations

import json
import logging
import re
from typing import Protocol

from src.domain.models import Product, Segment
from src.infrastructure.http.client import HttpClient, HttpClientError

logger = logging.getLogger(__name__)

_ALLOWED = ", ".join(s.value for s in Segment)
# Recovery scanner: matches any allowed segment literal in document order.
_SEGMENT_RE = re.compile("|".join(re.escape(s.value) for s in Segment))

SYSTEM_PROMPT = (
    "Ты — классификатор товаров маркетплейса по потребительскому сегменту. "
    f"Каждому товару присвой ровно один сегмент из списка: {_ALLOWED}. "
    "Решай по СОВОКУПНОСТИ признаков, а не только по цене: позиционирование "
    "(цена и глубина скидки), премиальность бренда и продавца, рейтинг и число "
    "отзывов, материалы/характеристики из названия и описания, ассортимент цветов. "
    "Дорогой ширпотреб без бренда — не «Премиум»; качественная вещь сильного бренда "
    "с высоким рейтингом — не «Эконом» лишь из-за скидки. "
    "Отвечай СТРОГО валидным JSON-массивом строк той же длины и в том же порядке, "
    "что и входной список, без пояснений и текста вокруг."
)


def classification_signals(product: Product) -> dict[str, object]:
    """Significant attributes that drive segmentation — the single source of truth
    for BOTH the LLM prompt and the cache key, so the two never drift apart.

    Only non-empty signals are included (a missing attribute isn't weighed and
    must not split the cache key)."""
    signals: dict[str, object] = {"Название": product.name}
    if product.brand:
        signals["Бренд"] = product.brand
    signals["Цена, ₽"] = round(product.price)
    if product.original_price and product.original_price > product.price:
        signals["Цена без скидки, ₽"] = round(product.original_price)
    if product.rating is not None:
        signals["Рейтинг"] = product.rating
    if product.feedbacks is not None:
        signals["Отзывов"] = product.feedbacks
    if product.supplier:
        signals["Продавец"] = product.supplier
    if product.colors:
        signals["Цвета"] = product.colors
    if product.description:
        signals["Описание"] = product.description
    return signals


def _render_signals(signals: dict[str, object]) -> str:
    """Render one product's signals as a compact, human-readable line."""
    parts = []
    for key, value in signals.items():
        rendered = ", ".join(value) if isinstance(value, list) else value
        parts.append(f"{key}: {rendered}")
    return " | ".join(parts)


class LlmError(Exception):
    """Raised when the LLM call fails or returns an unusable response."""


class LlmBackend(Protocol):
    async def classify_batch(self, products: list[Product]) -> list[Segment]: ...


def build_user_prompt(products: list[Product]) -> str:
    """Render a batch of products (with their full signal set) into one prompt."""
    lines = [
        "Классифицируй следующие товары по совокупности признаков. Верни ТОЛЬКО "
        f"JSON-массив строк-сегментов ({_ALLOWED}) длиной {len(products)} в том же "
        'порядке. Пример формата: ["Эконом", "Премиум", "Стандарт"].',
        "",
    ]
    for index, product in enumerate(products, start=1):
        lines.append(f"{index}. {_render_signals(classification_signals(product))}")
    return "\n".join(lines)


def _try_json_array_of_str(text: str) -> list[str] | None:
    """Return a JSON array of strings, tolerating surrounding prose/fences."""
    candidates = [text]
    start, end = text.find("["), text.rfind("]")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(value, list) and all(isinstance(x, str) for x in value):
            return value
    return None


def parse_segment_response(text: str) -> list[Segment]:
    """Turn a model reply into segments, order-preserving and resilient.

    Strict JSON array of strings is the happy path. Weak models sometimes emit
    invalid JSON (``[{"Эконом"}, ...]``) or wrap the answer in prose — so as a
    fallback we scan the text for allowed segment literals in document order. The
    caller still validates the count and applies a fallback on any mismatch."""
    raw = _try_json_array_of_str(text)
    if raw is None:
        raw = _SEGMENT_RE.findall(text)  # recover from malformed/prose output
    if not raw:
        raise LlmError("LLM response contained no recognizable segments")
    try:
        return [Segment(value.strip()) for value in raw]
    except ValueError as exc:
        raise LlmError(f"LLM returned an unknown segment: {exc}") from exc


class MockLlmBackend:
    """Deterministic price-threshold classifier (no network)."""

    def __init__(self, econom_below: float = 15000.0, premium_above: float = 50000.0) -> None:
        self._econom_below = econom_below
        self._premium_above = premium_above

    async def classify_batch(self, products: list[Product]) -> list[Segment]:
        segments: list[Segment] = []
        for product in products:
            if product.price < self._econom_below:
                segments.append(Segment.ECONOM)
            elif product.price >= self._premium_above:
                segments.append(Segment.PREMIUM)
            else:
                segments.append(Segment.STANDARD)
        return segments


class AnthropicBackend:
    """Real Claude backend. ``client`` is injected (an ``AsyncAnthropic``)."""

    def __init__(self, client, model: str, max_tokens: int = 2048) -> None:
        self._client = client
        self._model = model
        self._max_tokens = max_tokens

    async def classify_batch(self, products: list[Product]) -> list[Segment]:
        try:
            response = await self._client.messages.create(
                model=self._model,
                max_tokens=self._max_tokens,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": build_user_prompt(products)}],
            )
        except Exception as exc:  # noqa: BLE001 — normalize any SDK/transport error
            raise LlmError(f"Anthropic request failed: {exc}") from exc

        return parse_segment_response(response.content[0].text)


class OpenAICompatBackend:
    """Backend for any OpenAI-compatible chat API (Groq, OpenRouter, Ollama, …).

    Routes the call through our ``HttpClient`` so the provider's ``429`` /
    ``Retry-After`` rate-limit responses are retried with backoff automatically.
    Free providers (e.g. Groq + ``llama-3.1-8b-instant``) make this practical to
    run without paid quota.
    """

    def __init__(
        self,
        http: HttpClient,
        base_url: str,
        api_key: str,
        model: str,
        max_tokens: int = 2048,
    ) -> None:
        self._http = http
        self._url = f"{base_url.rstrip('/')}/chat/completions"
        self._api_key = api_key
        self._model = model
        self._max_tokens = max_tokens

    async def classify_batch(self, products: list[Product]) -> list[Segment]:
        body = {
            "model": self._model,
            "temperature": 0,
            "max_tokens": self._max_tokens,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(products)},
            ],
        }
        headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else None
        try:
            response = await self._http.post_json(self._url, json=body, headers=headers)
        except HttpClientError as exc:
            raise LlmError(f"OpenAI-compatible request failed: {exc}") from exc

        try:
            content = response["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LlmError(f"unexpected response shape: {response!r}") from exc

        return parse_segment_response(content)
