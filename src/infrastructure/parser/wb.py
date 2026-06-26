"""Wildberries product source (implements the ``ProductSource`` port).

Uses the public (unofficial) WB *search* JSON API that the website itself calls.
A category is selected by a free-text ``query`` (no internal shard/cat ids).

Anti-block / completeness strategy:

- **Endpoint ``search.wb.ru``** with a complete cross-site browser header set.
  (The storefront's same-origin ``www.wildberries.ru/__internal/u-search/...``
  endpoint exists too, but it is JS-challenge-gated — it needs a fully validated
  browser session, e.g. via undetected-chromedriver — so we default to the
  rate-limited-but-reachable ``search.wb.ru``; the URL is configurable.)
- **Filters-driven price segmentation**: the search API returns at most ~5 000
  items per query (≈50 pages). One ``resultset=filters`` request reveals the real
  ``total`` and price min/max, so we split the price range (``priceU``) *only where
  a range still exceeds the cap* — precise, not blind. For targets ≤ the cap a
  single range is enough.
- **De-duplication** by product id across ranges; **early stop** at ``target``.
- **Graceful degradation**: persistent upstream failure returns what was collected
  so far (with a checkpoint) instead of crashing the pipeline.
- Endpoints / headers / price extraction are configurable with fallbacks, because
  the unofficial API is versioned and drifts.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from urllib.parse import quote

from src.domain.models import Product
from src.domain.ports import SamplingStrategy, SessionProvider
from src.infrastructure.http.client import HttpClient, HttpClientError
from src.infrastructure.sampling.strategies import NaiveSampling

logger = logging.getLogger(__name__)

DETAIL_URL_TEMPLATE = "https://www.wildberries.ru/catalog/{id}/detail.aspx"
# Rate-limited but always reachable (cross-site) endpoint — the safe default.
DEFAULT_SEARCH_URL = "https://search.wb.ru/exactmatch/ru/common/v18/search"
# Same-origin SPA endpoint. Barely rate-limited *with a validated browser session*
# (a real-browser x_wbaas_token), which is what enables fast concurrent scraping.
INTERNAL_SEARCH_URL = (
    "https://www.wildberries.ru/__internal/u-search/exactmatch/ru/common/v18/search"
)
_CHECKPOINT_EVERY = 5
_PRICE_FILTER_NAME = "Цена"
_MIN_RANGE_KOP = 100  # 1 RUB — smallest range we will split to

_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)
_SEC_CH_UA = '"Chromium";v="124", "Google Chrome";v="124", "Not-A.Brand";v="99"'


def _ceil_div(a: int, b: int) -> int:
    return -(-a // b)


@dataclass(frozen=True)
class WbParserConfig:
    """Collection config driven by a free-text category ``query`` (from .env)."""

    query: str
    category_label: str = ""  # written into Product.category; defaults to query
    # Default = reachable cross-site endpoint. Point at INTERNAL_SEARCH_URL together
    # with a validated browser session to unlock fast concurrent collection.
    search_url: str = DEFAULT_SEARCH_URL
    # Optional browser anti-bot session ("name=val; name2=val2"). Empty => none.
    cookie: str = ""
    # SPA build-version header the __internal endpoint expects; drifts over time.
    spa_version: str = "13.21.4"
    # Off-category noise filter: "none" | "subject" (keep only WB facet subjects).
    relevance_filter: str = "none"
    # Over-collect this many extra items when filtering is on, to offset products
    # dropped as noise (their freed slots aren't otherwise backfilled). finalize
    # trims back to the real target; only applied when relevance_filter != "none".
    overfetch: int = 0
    dest: int = -1257786
    currency: str = "rub"
    lang: str = "ru"
    sort: str = "popular"
    page_size: int = 100
    max_pages: int = 60
    # Concurrent page fetches. Keep 1 for the rate-limited default endpoint; raise
    # it (e.g. 10-50) only with the __internal endpoint + a validated session.
    concurrency: int = 1
    # WB caps a single query at ~5000 items; split price ranges above this.
    max_per_query: int = 5000
    max_split_depth: int = 10
    price_min: int = 0  # RUB, fallback bounds when filters are unavailable
    price_max: int = 1_000_000


def _products_node(raw: dict) -> list[dict]:
    """Locate the product list, tolerating both response envelopes."""
    data = raw.get("data")
    if isinstance(data, dict) and isinstance(data.get("products"), list):
        return data["products"]
    if isinstance(raw.get("products"), list):
        return raw["products"]
    return []


def _extract_price(item: dict) -> float | None:
    """Extract price in major units, with fallbacks across API versions."""
    sizes = item.get("sizes") or []
    if sizes:
        price = sizes[0].get("price") or {}
        for key in ("product", "total"):
            value = price.get(key)
            if value:
                return value / 100
    for legacy_key in ("salePriceU", "priceU"):
        value = item.get(legacy_key)
        if value:
            return value / 100
    return None


def _extract_original_price(item: dict) -> float | None:
    """Extract the pre-discount price in major units, if higher than the sale one."""
    sizes = item.get("sizes") or []
    if sizes:
        basic = (sizes[0].get("price") or {}).get("basic")
        if basic:
            return basic / 100
    # Legacy: priceU is the pre-discount price, salePriceU the discounted one.
    if item.get("salePriceU") and item.get("priceU"):
        return item["priceU"] / 100
    return None


def _extract_rating(item: dict) -> float | None:
    """Product rating, tolerating the keys WB has used across API versions."""
    for key in ("reviewRating", "rating", "nmReviewRating"):
        value = item.get(key)
        if value:
            return float(value)
    return None


def _extract_colors(item: dict) -> list[str]:
    return [c["name"].strip() for c in (item.get("colors") or []) if c.get("name")]


def parse_products(raw: dict, category: str, collected_at: datetime) -> list[Product]:
    """Map a raw WB catalog response into validated ``Product`` objects.

    Items missing required fields (price, name, id) are skipped and logged so a
    single malformed entry never aborts the whole page.
    """
    products: list[Product] = []
    for item in _products_node(raw):
        price = _extract_price(item)
        pid = item.get("id")
        name = (item.get("name") or "").strip()
        if price is None or pid is None or not name:
            logger.debug("skipping malformed WB item: id=%s name=%r", pid, name)
            continue
        products.append(
            Product(
                id=pid,
                name=name,
                price=price,
                currency="RUB",
                url=DETAIL_URL_TEMPLATE.format(id=pid),
                category=category,
                description=(item.get("description") or "").strip(),
                collected_at=collected_at,
                subject_id=item.get("subjectId"),
                brand=(item.get("brand") or "").strip(),
                supplier=(item.get("supplier") or "").strip(),
                rating=_extract_rating(item),
                feedbacks=item.get("feedbacks"),
                colors=_extract_colors(item),
                original_price=_extract_original_price(item),
            )
        )
    return products


def parse_subject_facet(raw: dict) -> set[int]:
    """Extract the set of category (subject) ids WB associates with the query.

    Read from the ``xsubject`` facet of a ``resultset=filters`` response. Empty set
    means "unknown" -> callers must then NOT filter (never over-drop).
    """
    data = raw.get("data") if isinstance(raw, dict) else None
    if not isinstance(data, dict):
        return set()
    for _filter in data.get("filters") or []:
        if _filter.get("key") == "xsubject":
            return {it["id"] for it in (_filter.get("items") or []) if it.get("id") is not None}
    return set()


def parse_filters(raw: dict) -> tuple[int, int, int] | None:
    """Extract ``(total, min_price_kop, max_price_kop)`` from a filters response.

    Returns None when the payload is not a filters response (e.g. a catalog page),
    so callers can fall back to configured price bounds.
    """
    data = raw.get("data") if isinstance(raw, dict) else None
    if not isinstance(data, dict):
        return None
    total = data.get("total")
    if total is None:
        return None
    for _filter in data.get("filters") or []:
        if _filter.get("name") == _PRICE_FILTER_NAME:
            lo, hi = _filter.get("minPriceU"), _filter.get("maxPriceU")
            if lo is not None and hi is not None:
                return int(total), int(lo), int(hi)
    return None


class WildberriesSource:
    """Collects products from Wildberries (``ProductSource`` implementation)."""

    def __init__(
        self,
        http: HttpClient,
        config: WbParserConfig,
        clock: Callable[[], datetime],
        checkpoint: Callable[[list[Product]], None] = lambda _products: None,
        session_provider: SessionProvider | None = None,
        sampling: SamplingStrategy | None = None,
    ) -> None:
        self._http = http
        self._config = config
        self._clock = clock
        self._checkpoint = checkpoint
        self._session_provider = session_provider
        self._sampling = sampling or NaiveSampling()
        self._session_cookie = ""  # filled by a primed browser session, if any
        self._allowed_subjects: set[int] = set()  # WB facet subjects; empty => no filter

    @property
    def _category_label(self) -> str:
        return self._config.category_label or self._config.query

    @property
    def _effective_cookie(self) -> str:
        # A freshly primed browser session is more trusted than a static .env one.
        return self._session_cookie or self._config.cookie

    @property
    def _is_internal_endpoint(self) -> bool:
        return "/__internal/" in self._config.search_url

    @property
    def _request_headers(self) -> dict[str, str]:
        # WB's WAF scores header completeness; the right set depends on whether we
        # hit the cross-site search.wb.ru or the same-origin __internal endpoint.
        headers = {
            "accept": "*/*",
            "accept-language": "ru-RU,ru;q=0.9",
            "sec-ch-ua": _SEC_CH_UA,
            "sec-ch-ua-mobile": "?0",
            "sec-ch-ua-platform": '"Windows"',
            "sec-fetch-dest": "empty",
            "sec-fetch-mode": "cors",
            "user-agent": _USER_AGENT,
            # Referer must be ASCII-safe (browsers URL-encode the query).
            "referer": (
                "https://www.wildberries.ru/catalog/0/search.aspx?search="
                f"{quote(self._config.query)}"
            ),
        }
        if self._is_internal_endpoint:
            headers |= {
                "sec-fetch-site": "same-origin",
                "x-requested-with": "XMLHttpRequest",
                "x-userid": "0",
                "priority": "u=1, i",
                "x-spa-version": self._config.spa_version,
            }
        else:
            headers |= {"origin": "https://www.wildberries.ru", "sec-fetch-site": "cross-site"}
        if self._effective_cookie:
            headers["Cookie"] = self._effective_cookie
        return headers

    def _base_params(self, resultset: str) -> dict[str, str | int]:
        return {
            "appType": 1,
            "curr": self._config.currency,
            "dest": self._config.dest,
            "lang": self._config.lang,
            "query": self._config.query,
            "resultset": resultset,
            "sort": self._config.sort,
            "spp": 30,
            "suppressSpellcheck": "false",
        }

    def _catalog_params(self, page: int, lo_kop: int, hi_kop: int) -> dict[str, str | int]:
        return {**self._base_params("catalog"), "page": page, "priceU": f"{lo_kop};{hi_kop}"}

    def _filters_params(self, lo_kop: int | None, hi_kop: int | None) -> dict[str, str | int]:
        params = self._base_params("filters")
        if lo_kop is not None and hi_kop is not None:
            params["priceU"] = f"{lo_kop};{hi_kop}"
        return params

    async def collect(self, target: int) -> list[Product]:
        # NB: no storefront "warmup" GET — it returns WB's anti-bot 498 and only
        # burns rate-limit budget. An optional browser SessionProvider solves the
        # JS challenge out-of-band and hands us cleared cookies instead.
        await self._prime_session()
        collected: dict[str, Product] = {}
        semaphore = asyncio.Semaphore(max(1, self._config.concurrency))
        eff_target = self._sampling.effective_target(target)
        # When filtering off-category noise, aim higher: dropped items don't backfill,
        # so over-collect a buffer and let finalize trim back to the real target.
        if self._config.relevance_filter != "none":
            eff_target += self._config.overfetch
        stop_early = self._sampling.stop_early()
        try:
            ranges = await self._plan_price_ranges(
                eff_target, full=self._sampling.needs_full_partition()
            )
            limits = self._sampling.range_limits(ranges, eff_target)
            logger.info("planned %d price range(s) for target=%d", len(ranges), target)
            for (lo_kop, hi_kop, total), limit in zip(ranges, limits, strict=True):
                if stop_early and len(collected) >= target:
                    break
                if limit <= 0:
                    continue
                degraded = await self._drain_range(
                    lo_kop, hi_kop, total, limit, collected, semaphore
                )
                if degraded:
                    logger.warning("graceful degradation: kept partial range, stopping")
                    break
        except HttpClientError as exc:
            logger.warning("graceful degradation: stopping collection early (%s)", exc)

        result = self._sampling.finalize(list(collected.values()), target)
        self._checkpoint(result)
        logger.info("collected %d products (target=%d)", len(result), target)
        return result

    async def _prime_session(self) -> None:
        """Obtain a cleared browser session up front, if a provider is wired."""
        if self._session_provider is None:
            return
        session = await self._session_provider.prime()
        self._session_cookie = session.cookie
        if session.cookie:
            logger.info("using primed browser session for WB requests")

    async def _fetch_filters_raw(self, lo_kop: int | None, hi_kop: int | None) -> dict:
        raw = await self._http.get_json(
            self._config.search_url,
            params=self._filters_params(lo_kop, hi_kop),
            headers=self._request_headers,
        )
        return raw if isinstance(raw, dict) else {}

    async def _fetch_filters(
        self, lo_kop: int | None, hi_kop: int | None
    ) -> tuple[int, int, int] | None:
        return parse_filters(await self._fetch_filters_raw(lo_kop, hi_kop))

    async def _plan_price_ranges(
        self, target: int, full: bool = False
    ) -> list[tuple[int, int, int | None]]:
        """Compute price ranges (kopecks) + their item ``total`` (None if unknown).

        One filters request reveals the real total + price span (and the subject
        facet for noise removal). ``full`` forces a complete partition into ≤cap
        bands (needed to spread a representative sample across the price spectrum);
        otherwise we split only when ``target`` exceeds the per-query cap.
        """
        raw = await self._fetch_filters_raw(None, None)
        if self._config.relevance_filter == "subject":
            self._allowed_subjects = parse_subject_facet(raw)
            if self._allowed_subjects:
                logger.info("relevance filter active: subjects=%s", sorted(self._allowed_subjects))
        base = parse_filters(raw)
        if base is None:  # filters unavailable -> fall back to configured bounds
            return [(self._config.price_min * 100, self._config.price_max * 100, None)]
        total, lo_kop, hi_kop = base
        if not full and (
            total <= self._config.max_per_query or target <= self._config.max_per_query
        ):
            return [(lo_kop, hi_kop, total)]
        return await self._split_range(lo_kop, hi_kop, depth=0)

    async def _split_range(
        self, lo_kop: int, hi_kop: int, depth: int
    ) -> list[tuple[int, int, int | None]]:
        """Binary-split a price range until each part is under the per-query cap."""
        base = await self._fetch_filters(lo_kop, hi_kop)
        total = base[0] if base else None
        if (
            depth > self._config.max_split_depth
            or base is None
            or total <= self._config.max_per_query
            or (hi_kop - lo_kop) <= _MIN_RANGE_KOP
        ):
            return [(lo_kop, hi_kop, total)]
        mid_kop = ((lo_kop // 100) + (hi_kop // 100)) // 2 * 100
        if mid_kop <= lo_kop:
            return [(lo_kop, hi_kop, total)]
        left = await self._split_range(lo_kop, mid_kop, depth + 1)
        right = await self._split_range(mid_kop + 100, hi_kop, depth + 1)
        return left + right

    async def _fetch_catalog_page(self, lo_kop: int, hi_kop: int, page: int) -> list[Product]:
        raw = await self._http.get_json(
            self._config.search_url,
            params=self._catalog_params(page, lo_kop, hi_kop),
            headers=self._request_headers,
        )
        products = parse_products(
            raw if isinstance(raw, dict) else {}, self._category_label, self._clock()
        )
        return [p for p in products if self._is_relevant(p)]

    def _is_relevant(self, product: Product) -> bool:
        """Drop only confirmed off-category items; never over-drop.

        Keeps everything unless the subject filter is on AND we actually know the
        category's subjects AND the item declares a subject outside that set.
        """
        if not self._allowed_subjects or product.subject_id is None:
            return True
        return product.subject_id in self._allowed_subjects

    async def _drain_range(
        self,
        lo_kop: int,
        hi_kop: int,
        total: int | None,
        limit: int,
        collected: dict[str, Product],
        semaphore: asyncio.Semaphore,
    ) -> bool:
        """Collect up to ``limit`` items from one price range.

        Returns True if it degraded (persistent error). With a known ``total`` the
        exact pages are fetched **concurrently** (bounded by ``semaphore``) — this is
        what makes a validated __internal session fast. Without it (filters
        unavailable) we fall back to sequential pagination.
        """
        if total is None:
            return await self._drain_sequential(lo_kop, hi_kop, limit, collected)

        pages = min(
            self._config.max_pages,
            _ceil_div(total, self._config.page_size),
            max(1, _ceil_div(limit, self._config.page_size)),
        )

        async def fetch(page: int) -> list[Product]:
            async with semaphore:
                return await self._fetch_catalog_page(lo_kop, hi_kop, page)

        results = await asyncio.gather(
            *(fetch(page) for page in range(1, pages + 1)), return_exceptions=True
        )
        degraded = False
        added = 0
        for result in results:  # in page order (gather preserves it) -> stable output
            if isinstance(result, HttpClientError):
                degraded = True
                continue
            if isinstance(result, BaseException):
                raise result
            for product in result:
                if added >= limit:  # respect this band's quota (keeps spread exact)
                    break
                if product.id not in collected:
                    collected[product.id] = product
                    added += 1
        self._checkpoint(list(collected.values()))
        return degraded

    async def _drain_sequential(
        self, lo_kop: int, hi_kop: int, limit: int, collected: dict[str, Product]
    ) -> bool:
        """Page through a range one page at a time (used when total is unknown).

        Stops once this range has contributed ``limit`` items or a page is partial.
        """
        base = len(collected)
        for page in range(1, self._config.max_pages + 1):
            products = await self._fetch_catalog_page(lo_kop, hi_kop, page)
            if not products:
                return False
            for product in products:
                collected.setdefault(product.id, product)
            if page % _CHECKPOINT_EVERY == 0:
                self._checkpoint(list(collected.values()))
            if (len(collected) - base) >= limit or len(products) < self._config.page_size:
                return False
        return False
