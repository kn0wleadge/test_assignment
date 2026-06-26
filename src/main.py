"""Composition root: wire concrete adapters per configuration and run.

This is the only place that knows about both configuration and concrete
infrastructure. Everything below the pipeline depends on ports, not on this file.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime
from pathlib import Path

import httpx

from src.application.pipeline import Pipeline, PipelineResult
from src.application.report import format_report, write_products_json
from src.config import Settings
from src.domain.ports import Classifier, CrmClient
from src.infrastructure.cache.segment_cache import FileSegmentCache
from src.infrastructure.crm.bitrix import BitrixCrmClient, MockCrmClient
from src.infrastructure.http.client import HttpClient, RetryConfig
from src.infrastructure.http.rate_limiter import AdaptiveRateLimiter, RateLimitConfig
from src.infrastructure.llm.backend import (
    AnthropicBackend,
    MockLlmBackend,
    OpenAICompatBackend,
)
from src.infrastructure.llm.classifier import BatchClassifier
from src.infrastructure.parser.wb import (
    DEFAULT_SEARCH_URL,
    INTERNAL_SEARCH_URL,
    WbParserConfig,
    WildberriesSource,
)
from src.infrastructure.sampling.strategies import build_sampling

logger = logging.getLogger("pipeline")


def _build_classifier(settings: Settings, cache: FileSegmentCache, http: HttpClient) -> Classifier:
    if settings.mock_llm:
        logger.info("LLM: using MockLlmBackend (MOCK_LLM=true)")
        backend = MockLlmBackend(settings.econom_below, settings.premium_above)
    elif settings.llm_provider == "openai_compat":
        logger.info(
            "LLM: using OpenAI-compatible backend (%s, model=%s)",
            settings.llm_base_url,
            settings.llm_model,
        )
        backend = OpenAICompatBackend(
            http, settings.llm_base_url, settings.llm_api_key, settings.llm_model
        )
    else:
        from anthropic import AsyncAnthropic

        logger.info("LLM: using Anthropic backend (model=%s)", settings.llm_model)
        client = AsyncAnthropic(api_key=settings.anthropic_api_key)
        backend = AnthropicBackend(client, settings.llm_model)
    return BatchClassifier(
        backend,
        cache,
        batch_size=settings.llm_batch_size,
        concurrency=settings.llm_concurrency,
    )


def _build_crm(settings: Settings, http: HttpClient) -> CrmClient:
    if settings.mock_crm:
        logger.info("CRM: using MockCrmClient (MOCK_CRM=true)")
        return MockCrmClient()
    logger.info("CRM: using Bitrix24 webhook")
    return BitrixCrmClient(http, settings.bitrix_webhook_url, settings.bitrix_responsible_id)


def _wb_rate_limiter(settings: Settings) -> AdaptiveRateLimiter:
    return AdaptiveRateLimiter(
        RateLimitConfig(
            min_interval=settings.wb_min_interval,
            max_interval=settings.wb_max_interval,
            increase_factor=settings.wb_rate_increase_factor,
            additive_decrease=settings.wb_rate_additive_decrease,
        )
    )


def _build_wb(settings: Settings):
    """Build the WB HTTP client + optional browser session provider + a closer.

    Returns ``(http, session_provider, aclose)``. With ``WB_USE_BROWSER_SESSION``
    the transport is curl_cffi (Chrome TLS/HTTP2 fingerprint), a Playwright provider
    primes anti-bot cookies, and AIMD pacing is OFF (the __internal endpoint is
    fetched concurrently instead). Otherwise a plain, AIMD-paced httpx client is used.
    """
    retry = RetryConfig(max_retries=settings.wb_max_retries, max_delay=settings.wb_max_backoff)

    if settings.wb_use_browser_session:
        from src.infrastructure.http.curl_client import (
            build_curl_cffi_client,
            curl_network_errors,
        )
        from src.infrastructure.session.playwright_provider import PlaywrightSessionProvider

        logger.info(
            "WB: curl_cffi transport (impersonate=%s) + Playwright session, concurrent",
            settings.wb_impersonate,
        )
        client = build_curl_cffi_client(
            impersonate=settings.wb_impersonate, proxy=settings.wb_proxy
        )
        # No AIMD here: the validated __internal session is fetched concurrently.
        http = HttpClient(client, retry=retry, network_errors=curl_network_errors())
        provider = PlaywrightSessionProvider(headless=settings.wb_headless)
        return http, provider, client.aclose

    logger.info("WB: httpx transport, AIMD-paced (no browser session)")
    client = httpx.AsyncClient(timeout=20.0)
    http = HttpClient(client, retry=retry, rate_limiter=_wb_rate_limiter(settings))
    return http, None, client.aclose


async def run(settings: Settings) -> PipelineResult:
    data_dir = Path(settings.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    wb_http, wb_session_provider, wb_aclose = _build_wb(settings)
    async with (
        httpx.AsyncClient(timeout=30.0) as llm_client,
        httpx.AsyncClient(timeout=20.0) as crm_client,
    ):
        try:
            # Browser session unlocks the fast same-origin __internal endpoint +
            # concurrency; otherwise use the reachable, AIMD-paced search.wb.ru.
            internal = settings.wb_use_browser_session
            wb_config = WbParserConfig(
                query=settings.category_query,
                category_label=settings.category_label,
                cookie=settings.wb_cookie,
                search_url=INTERNAL_SEARCH_URL if internal else DEFAULT_SEARCH_URL,
                spa_version=settings.wb_spa_version,
                concurrency=settings.wb_concurrency if internal else 1,
                relevance_filter=settings.wb_relevance_filter,
                overfetch=settings.wb_overfetch,
                page_size=settings.wb_page_size,
                max_pages=settings.wb_max_pages,
                price_min=settings.wb_price_min,
                price_max=settings.wb_price_max,
            )
            source = WildberriesSource(
                http=wb_http,
                config=wb_config,
                clock=lambda: datetime.now(UTC),
                checkpoint=lambda products: write_products_json(
                    products, data_dir / "raw_products.json"
                ),
                session_provider=wb_session_provider,
                sampling=build_sampling(settings.wb_sampling),
            )
            cache = FileSegmentCache(data_dir / "segment_cache.json")
            classifier = _build_classifier(
                settings, cache, HttpClient(llm_client, retry=RetryConfig())
            )
            crm = _build_crm(settings, HttpClient(crm_client, retry=RetryConfig()))

            pipeline = Pipeline(
                source=source,
                classifier=classifier,
                crm=crm,
                target=settings.effective_target,
                top_n=settings.crm_top_n,
                on_products=lambda products: write_products_json(
                    products, data_dir / "enriched_products.json"
                ),
            )
            result = await pipeline.run()
        finally:
            await wb_aclose()

    report = format_report(result)
    print(report)
    (data_dir / "report.txt").write_text(report, encoding="utf-8")
    return result


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    asyncio.run(run(Settings()))


if __name__ == "__main__":
    main()
