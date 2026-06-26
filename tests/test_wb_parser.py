"""I3 — Wildberries source. RED first.

Pure mapping (`parse_products`) is unit-tested directly; the collection
orchestration (`WildberriesSource`) is tested over respx-mocked HTTP with an
injected clock and sleep so everything is deterministic and offline.
"""

from datetime import datetime

import httpx
import respx

from src.domain.models import BrowserSession, Product
from src.infrastructure.http.client import HttpClient, RetryConfig
from src.infrastructure.parser.wb import (
    INTERNAL_SEARCH_URL,
    WbParserConfig,
    WildberriesSource,
    parse_filters,
    parse_products,
    parse_subject_facet,
)
from src.infrastructure.sampling.strategies import RepresentativeSampling

FIXED_NOW = datetime(2026, 6, 25, 12, 0, 0)
SEARCH_BASE = "https://search.wb.ru/exactmatch/ru/common/v18/search"


def _item(pid: int, name: str = "Phone", product_price: int | None = 1500000, **extra):
    item: dict = {"id": pid, "name": name}
    if product_price is not None:
        item["sizes"] = [{"price": {"product": product_price, "total": product_price}}]
    item.update(extra)
    return item


def _raw(*items) -> dict:
    return {"data": {"products": list(items)}}


def _filters(total: int, lo_kop: int = 0, hi_kop: int = 20000, subjects=None) -> dict:
    """A resultset=filters payload exposing total + price span (+ optional facet)."""
    facets = [{"name": "Цена", "minPriceU": lo_kop, "maxPriceU": hi_kop}]
    if subjects is not None:
        facets.append({"key": "xsubject", "items": [{"id": s, "name": str(s)} for s in subjects]})
    return {"data": {"total": total, "filters": facets}}


# ---------- Pure mapping: parse_products ----------


def test_parse_products_happy():
    raw = _raw(_item(111, "Phone A"), _item(222, "Phone B", product_price=2000000))
    products = parse_products(raw, category="Смартфоны", collected_at=FIXED_NOW)

    assert [p.id for p in products] == ["111", "222"]
    assert products[0].price == 15000.0
    assert products[0].url == "https://www.wildberries.ru/catalog/111/detail.aspx"
    assert products[0].category == "Смартфоны"
    assert products[0].collected_at == FIXED_NOW
    assert all(isinstance(p, Product) for p in products)


def test_parse_products_price_fallback_to_legacy_fields():
    raw = _raw({"id": 1, "name": "Legacy", "salePriceU": 999900})
    products = parse_products(raw, category="C", collected_at=FIXED_NOW)
    assert products[0].price == 9999.0


def test_parse_products_supports_products_without_data_envelope():
    raw = {"products": [_item(5, "Top-level")]}
    products = parse_products(raw, category="C", collected_at=FIXED_NOW)
    assert [p.id for p in products] == ["5"]


def test_parse_products_skips_invalid_items_gracefully():
    raw = _raw(
        _item(1, "Good"),
        _item(2, "NoPrice", product_price=None),  # no price anywhere -> skip
        {"id": 3, "sizes": [{"price": {"product": 100}}]},  # no name -> skip
    )
    products = parse_products(raw, category="C", collected_at=FIXED_NOW)
    assert [p.id for p in products] == ["1"]


# ---------- Pure mapping: parse_filters ----------


def test_parse_filters_extracts_total_and_price_span():
    raw = {
        "data": {
            "total": 1234,
            "filters": [{"name": "Бренд"}, {"name": "Цена", "minPriceU": 500, "maxPriceU": 900000}],
        }
    }
    assert parse_filters(raw) == (1234, 500, 900000)


def test_parse_filters_returns_none_for_catalog_payload():
    assert parse_filters(_raw(_item(1))) is None  # no "total"
    assert parse_filters({"data": {"total": 5}}) is None  # no price filter


def test_parse_products_extracts_subject_id():
    raw = _raw(_item(1, subjectId=180), _item(2))  # second item has no subjectId
    ps = parse_products(raw, category="C", collected_at=FIXED_NOW)
    assert ps[0].subject_id == 180
    assert ps[1].subject_id is None


def test_parse_products_extracts_holistic_attributes():
    raw = _raw(
        _item(
            1,
            brand="Levi's",
            supplier="ООО Джинсы",
            reviewRating=4.7,
            feedbacks=1234,
            colors=[{"name": "синий"}, {"name": "чёрный"}],
            sizes=[{"price": {"product": 990000, "total": 990000, "basic": 1490000}}],
        )
    )
    p = parse_products(raw, category="C", collected_at=FIXED_NOW)[0]
    assert p.brand == "Levi's"
    assert p.supplier == "ООО Джинсы"
    assert p.rating == 4.7
    assert p.feedbacks == 1234
    assert p.colors == ["синий", "чёрный"]
    assert p.price == 9900.0  # discounted (product)
    assert p.original_price == 14900.0  # pre-discount (basic)


def test_parse_products_holistic_attributes_default_when_absent():
    p = parse_products(_raw(_item(1)), category="C", collected_at=FIXED_NOW)[0]
    assert p.brand == ""
    assert p.supplier == ""
    assert p.rating is None
    assert p.feedbacks is None
    assert p.colors == []
    assert p.original_price is None  # no basic price in fixture


def test_parse_products_rating_falls_back_across_fields():
    # WB exposes the product rating under different keys across API versions.
    raw = _raw(_item(1, nmReviewRating=4.2))
    assert parse_products(raw, category="C", collected_at=FIXED_NOW)[0].rating == 4.2


def test_parse_subject_facet_extracts_ids():
    raw = _filters(total=5, subjects=[180, 1687, 11])
    assert parse_subject_facet(raw) == {180, 1687, 11}


def test_parse_subject_facet_empty_when_absent():
    assert parse_subject_facet(_raw(_item(1))) == set()
    assert parse_subject_facet(_filters(total=5)) == set()  # facet not present


# ---------- Collection orchestration: WildberriesSource ----------


def _source(
    http: HttpClient, *, session_provider=None, sampling=None, **cfg_overrides
) -> WildberriesSource:
    cfg = WbParserConfig(
        query="смартфоны",
        category_label="Смартфоны",
        page_size=2,
        max_pages=2,
        price_min=0,
        price_max=200,
        **cfg_overrides,
    )
    return WildberriesSource(
        http=http,
        config=cfg,
        clock=lambda: FIXED_NOW,
        session_provider=session_provider,
        sampling=sampling,
    )


class FakeSessionProvider:
    """Stands in for a browser session provider in offline parser tests."""

    def __init__(self, cookie: str) -> None:
        self._cookie = cookie
        self.primed = 0

    async def prime(self) -> BrowserSession:
        self.primed += 1
        return BrowserSession(cookie=self._cookie)


def _http() -> HttpClient:
    # Real client, but with instant retries (no waiting) for any transient codes.
    return HttpClient(
        httpx.AsyncClient(),
        retry=RetryConfig(max_retries=2),
        sleep=lambda _d: _noop(),
        rng=lambda: 0.5,
    )


async def _noop():
    return None


@respx.mock
async def test_collect_paginates_until_target():
    def responder(request: httpx.Request) -> httpx.Response:
        p = request.url.params
        if p.get("resultset") == "filters":  # under cap -> single range
            return httpx.Response(200, json=_filters(total=3, lo_kop=0, hi_kop=200))
        page = int(p.get("page"))
        if page == 1:
            return httpx.Response(200, json=_raw(_item(1), _item(2)))
        return httpx.Response(200, json=_raw(_item(3)))  # partial page -> exhausted

    respx.get(url__startswith=SEARCH_BASE).mock(side_effect=responder)
    source = _source(_http())
    products = await source.collect(target=10)
    assert [p.id for p in products] == ["1", "2", "3"]


@respx.mock
async def test_collect_dedupes_and_early_stops_at_target():
    def responder(request: httpx.Request) -> httpx.Response:
        p = request.url.params
        if p.get("resultset") == "filters":
            return httpx.Response(200, json=_filters(total=3, lo_kop=0, hi_kop=200))
        page = int(p.get("page"))
        if page == 1:
            return httpx.Response(200, json=_raw(_item(1), _item(2)))
        return httpx.Response(200, json=_raw(_item(2), _item(3)))  # 2 is a duplicate

    respx.get(url__startswith=SEARCH_BASE).mock(side_effect=responder)
    source = _source(_http())
    products = await source.collect(target=3)
    assert sorted(p.id for p in products) == ["1", "2", "3"]


@respx.mock
async def test_collect_splits_price_range_by_filters_total_above_cap():
    # cap=3: the full span reports total=10 (>cap) -> split into halves, each <=cap.
    def responder(request: httpx.Request) -> httpx.Response:
        p = request.url.params
        price = p.get("priceU")
        if p.get("resultset") == "filters":
            if price in (None, "0;40000"):  # base + full span -> over cap
                return httpx.Response(200, json=_filters(total=10, lo_kop=0, hi_kop=40000))
            return httpx.Response(200, json=_filters(total=3, lo_kop=0, hi_kop=0))  # halves ok
        page = int(p.get("page"))
        if price == "0;20000":
            return httpx.Response(200, json=_raw(_item(1), _item(2)) if page == 1 else _raw())
        if price == "20100;40000":
            return httpx.Response(
                200, json=_raw(_item(901), _item(902)) if page == 1 else _raw(_item(903))
            )
        return httpx.Response(200, json=_raw())

    respx.get(url__startswith=SEARCH_BASE).mock(side_effect=responder)
    source = _source(_http(), max_per_query=3)
    products = await source.collect(target=5)

    ids = {p.id for p in products}
    assert len(ids) == 5
    assert "901" in ids  # came from the split upper-half range


@respx.mock
async def test_collect_degrades_gracefully_on_persistent_errors():
    checkpoints: list[list[Product]] = []

    def responder(request: httpx.Request) -> httpx.Response:
        p = request.url.params
        if p.get("resultset") == "filters":
            return httpx.Response(200, json=_filters(total=4, lo_kop=0, hi_kop=200))
        page = int(p.get("page"))
        if page == 1:
            return httpx.Response(200, json=_raw(_item(1), _item(2)))
        return httpx.Response(500)  # page 2 dies for good

    respx.get(url__startswith=SEARCH_BASE).mock(side_effect=responder)
    source = _source(_http())
    source._checkpoint = lambda products: checkpoints.append(list(products))

    products = await source.collect(target=100)

    assert [p.id for p in products] == ["1", "2"]  # kept what it had, no crash
    assert checkpoints and checkpoints[-1][0].id == "1"


@respx.mock
async def test_demo_mode_small_target():
    respx.get(url__startswith=SEARCH_BASE).mock(
        return_value=httpx.Response(200, json=_raw(_item(1), _item(2)))
    )
    source = _source(_http())
    products = await source.collect(target=1)
    assert len(products) == 1


@respx.mock
async def test_collect_sends_query_and_labels_category():
    route = respx.get(url__startswith=SEARCH_BASE).mock(
        return_value=httpx.Response(200, json=_raw(_item(1)))
    )
    source = _source(_http())
    products = await source.collect(target=1)

    sent = route.calls.last.request.url.params
    assert sent.get("query") == "смартфоны"
    assert sent.get("resultset") == "catalog"
    assert products[0].category == "Смартфоны"  # category_label written into Product


@respx.mock
async def test_collect_sends_browser_headers():
    route = respx.get(url__startswith=SEARCH_BASE).mock(
        return_value=httpx.Response(200, json=_raw(_item(1)))
    )
    source = _source(_http())
    await source.collect(target=1)

    headers = route.calls.last.request.headers
    assert "Mozilla" in headers["user-agent"]
    assert headers["referer"].startswith("https://www.wildberries.ru")
    # Cross-site header set for search.wb.ru (validated to return 200 from WB).
    assert headers["origin"] == "https://www.wildberries.ru"
    assert headers["sec-fetch-site"] == "cross-site"
    assert headers["sec-ch-ua"]


@respx.mock
async def test_collect_representative_spreads_across_price_bands():
    # cap=3 -> full span (total 10) splits into two bands; representative draws
    # from BOTH (naive would early-stop in the cheapest band only).
    def responder(request: httpx.Request) -> httpx.Response:
        p = request.url.params
        price = p.get("priceU")
        if p.get("resultset") == "filters":
            if price in (None, "0;40000"):
                return httpx.Response(200, json=_filters(total=10, lo_kop=0, hi_kop=40000))
            return httpx.Response(200, json=_filters(total=3, lo_kop=0, hi_kop=0))  # each half
        if price == "0;20000":
            return httpx.Response(200, json=_raw(_item(101), _item(102)))
        if price == "20100;40000":
            return httpx.Response(200, json=_raw(_item(201), _item(202)))
        return httpx.Response(200, json=_raw())

    respx.get(url__startswith=SEARCH_BASE).mock(side_effect=responder)
    source = _source(_http(), sampling=RepresentativeSampling(), max_per_query=3)
    products = await source.collect(target=4)

    ids = {p.id for p in products}
    assert "101" in ids and "201" in ids  # spread across cheap AND expensive bands


@respx.mock
async def test_collect_subject_filter_drops_out_of_facet_keeps_unknown():
    def responder(request: httpx.Request) -> httpx.Response:
        p = request.url.params
        if p.get("resultset") == "filters":
            return httpx.Response(200, json=_filters(total=3, lo_kop=0, hi_kop=200, subjects=[180]))
        page = int(p.get("page"))
        if page == 1:
            return httpx.Response(
                200,
                json=_raw(_item(1, subjectId=180), _item(2, subjectId=999), _item(3)),
            )
        return httpx.Response(200, json=_raw())

    respx.get(url__startswith=SEARCH_BASE).mock(side_effect=responder)
    source = _source(_http(), relevance_filter="subject")
    products = await source.collect(target=10)

    ids = {p.id for p in products}
    assert "1" in ids  # subjectId in facet -> kept
    assert "3" in ids  # no subjectId -> kept (benefit of the doubt, never over-drop)
    assert "2" not in ids  # subjectId 999 not in facet -> dropped as noise


@respx.mock
async def test_overfetch_buffer_compensates_for_filtered_noise():
    # Each page carries 1 relevant (subject 180) + 1 off-category noise (subject 999).
    # Dropping noise leaves a representative pull short of target; an overfetch buffer
    # makes it collect extra so finalize still hits target exactly.
    def responder(request: httpx.Request) -> httpx.Response:
        p = request.url.params
        if p.get("resultset") == "filters":
            return httpx.Response(200, json=_filters(total=4, lo_kop=0, hi_kop=200, subjects=[180]))
        page = int(p.get("page"))
        if page > 2:
            return httpx.Response(200, json=_raw())
        return httpx.Response(
            200, json=_raw(_item(page * 10 + 1, subjectId=180), _item(page * 10 + 2, subjectId=999))
        )

    respx.get(url__startswith=SEARCH_BASE).mock(side_effect=responder)

    # No buffer: filtered noise leaves the result short of the target.
    short = await _source(
        _http(), sampling=RepresentativeSampling(), relevance_filter="subject"
    ).collect(target=2)
    assert len(short) < 2

    # With a buffer it over-collects, then finalize trims back to exactly target.
    full = await _source(
        _http(), sampling=RepresentativeSampling(), relevance_filter="subject", overfetch=2
    ).collect(target=2)
    assert len(full) == 2
    assert all(p.subject_id in (180, None) for p in full)  # only relevant kept


@respx.mock
async def test_overfetch_buffer_ignored_when_relevance_filter_off():
    route = respx.get(url__startswith=SEARCH_BASE).mock(
        return_value=httpx.Response(200, json=_raw(_item(1), _item(2), _item(3)))
    )
    # Buffer only applies when filtering; with filter off it must not inflate the pull.
    source = _source(_http(), relevance_filter="none", overfetch=1000)
    products = await source.collect(target=2)
    assert len(products) == 2
    assert route.called


@respx.mock
async def test_collect_subject_filter_is_noop_when_facet_absent():
    def responder(request: httpx.Request) -> httpx.Response:
        p = request.url.params
        if p.get("resultset") == "filters":
            return httpx.Response(200, json=_filters(total=2, lo_kop=0, hi_kop=200))  # no facet
        page = int(p.get("page"))
        if page == 1:
            return httpx.Response(200, json=_raw(_item(1, subjectId=180), _item(2, subjectId=999)))
        return httpx.Response(200, json=_raw())

    respx.get(url__startswith=SEARCH_BASE).mock(side_effect=responder)
    source = _source(_http(), relevance_filter="subject")
    products = await source.collect(target=10)

    assert {p.id for p in products} == {"1", "2"}  # no facet -> never filter


@respx.mock
async def test_collect_keeps_all_when_relevance_filter_none():
    def responder(request: httpx.Request) -> httpx.Response:
        p = request.url.params
        if p.get("resultset") == "filters":
            return httpx.Response(200, json=_filters(total=2, lo_kop=0, hi_kop=200, subjects=[180]))
        page = int(p.get("page"))
        if page == 1:
            return httpx.Response(200, json=_raw(_item(1, subjectId=180), _item(2, subjectId=999)))
        return httpx.Response(200, json=_raw())

    respx.get(url__startswith=SEARCH_BASE).mock(side_effect=responder)
    source = _source(_http(), relevance_filter="none")  # filtering off
    products = await source.collect(target=10)

    assert {p.id for p in products} == {"1", "2"}


@respx.mock
async def test_internal_endpoint_uses_same_origin_spa_headers():
    route = respx.get(url__startswith=INTERNAL_SEARCH_URL).mock(
        return_value=httpx.Response(200, json=_raw(_item(1)))
    )
    source = _source(_http(), search_url=INTERNAL_SEARCH_URL)
    await source.collect(target=1)

    headers = route.calls.last.request.headers
    # __internal is same-origin and needs the storefront's SPA/XHR headers.
    assert headers["sec-fetch-site"] == "same-origin"
    assert headers["x-requested-with"] == "XMLHttpRequest"
    assert headers["x-spa-version"]
    assert "origin" not in headers


@respx.mock
async def test_collect_sends_cookie_when_configured():
    # A real browser anti-bot session can be injected as a Cookie to look like a
    # cleared client (the key lever for sustained scraping from a single IP).
    route = respx.get(url__startswith=SEARCH_BASE).mock(
        return_value=httpx.Response(200, json=_raw(_item(1)))
    )
    source = _source(_http(), cookie="_wbauid=123; wbx-validation-key=abc")
    await source.collect(target=1)

    assert route.calls.last.request.headers["cookie"] == "_wbauid=123; wbx-validation-key=abc"


@respx.mock
async def test_collect_omits_cookie_header_when_not_configured():
    route = respx.get(url__startswith=SEARCH_BASE).mock(
        return_value=httpx.Response(200, json=_raw(_item(1)))
    )
    source = _source(_http())  # no cookie
    await source.collect(target=1)

    assert "cookie" not in route.calls.last.request.headers


@respx.mock
async def test_collect_primes_session_and_sends_its_cookie():
    route = respx.get(url__startswith=SEARCH_BASE).mock(
        return_value=httpx.Response(200, json=_raw(_item(1)))
    )
    provider = FakeSessionProvider("_wbauid=Z; wbx-validation-key=k")
    source = _source(_http(), session_provider=provider)
    await source.collect(target=1)

    assert provider.primed == 1
    assert route.calls.last.request.headers["cookie"] == "_wbauid=Z; wbx-validation-key=k"


@respx.mock
async def test_primed_session_cookie_overrides_config_cookie():
    route = respx.get(url__startswith=SEARCH_BASE).mock(
        return_value=httpx.Response(200, json=_raw(_item(1)))
    )
    provider = FakeSessionProvider("primed=1")
    source = _source(_http(), cookie="static=0", session_provider=provider)
    await source.collect(target=1)

    assert route.calls.last.request.headers["cookie"] == "primed=1"  # fresh wins


@respx.mock
async def test_empty_primed_session_falls_back_to_config_cookie():
    route = respx.get(url__startswith=SEARCH_BASE).mock(
        return_value=httpx.Response(200, json=_raw(_item(1)))
    )
    provider = FakeSessionProvider("")  # browser unavailable -> empty session
    source = _source(_http(), cookie="static=9", session_provider=provider)
    await source.collect(target=1)

    assert route.calls.last.request.headers["cookie"] == "static=9"


@respx.mock
async def test_collect_does_not_hit_storefront_warmup():
    # Empirically the storefront warmup returns WB's anti-bot 498 and only burns
    # rate-limit budget, so collection must go straight to the search API.
    front = respx.get("https://www.wildberries.ru/").mock(return_value=httpx.Response(498))
    respx.get(url__startswith=SEARCH_BASE).mock(
        return_value=httpx.Response(200, json=_raw(_item(1)))
    )

    source = _source(_http())
    products = await source.collect(target=1)

    assert not front.called  # no warmup request at all
    assert [p.id for p in products] == ["1"]
