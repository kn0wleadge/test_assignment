"""Application configuration via environment variables (pydantic-settings).

Defaults are intentionally **offline-safe**: ``mock_llm`` and ``mock_crm`` are
True so that a fresh checkout / CI run never needs real credentials. Set them to
False (and provide keys) for a live run.
"""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- run modes ---
    demo_mode: bool = False
    mock_llm: bool = True
    mock_crm: bool = True

    # --- collection ---
    target_products: int = 10_000
    demo_target: int = 50
    # Free-text category/keywords for the WB search endpoint (e.g. "смартфоны").
    category_query: str = "смартфоны"
    category_label: str = ""  # human label for Product.category; defaults to query
    # Optional browser anti-bot cookie ("name=val; ...") copied from DevTools.
    # Strongest single-IP lever: reuse a cleared session so WB's WAF trusts us.
    wb_cookie: str = ""
    wb_page_size: int = 100
    wb_max_pages: int = 60
    wb_price_min: int = 0
    wb_price_max: int = 1_000_000
    # --- WB anti-block pacing (AIMD) + retry, tuned for one IP without proxies ---
    # WB throttles its public search hard per-IP and returns a header-less HTML 429.
    # The only reliable lever on a single IP is to pace proactively and never trip it.
    wb_min_interval: float = 2.0  # base seconds between search requests
    wb_max_interval: float = 60.0  # ceiling once throttled
    wb_rate_increase_factor: float = 2.0  # multiplicative back-off on 429/5xx
    wb_rate_additive_decrease: float = 0.5  # cautious speed-up on success
    wb_max_retries: int = 8  # generous: throttle windows can outlast a few retries
    wb_max_backoff: float = 60.0  # cap per-retry wait (no Retry-After from WB)
    # --- Browser-grade client (production anti-bot): curl_cffi + Playwright ---
    # When true, prime a real-browser session (Playwright solves WB's JS challenge)
    # and send requests via curl_cffi, which mimics Chrome's TLS/HTTP2 fingerprint.
    # Needs the optional "browser" extra installed. Off by default (offline/CI safe).
    wb_use_browser_session: bool = False
    wb_impersonate: str = "chrome124"  # curl_cffi Chrome profile
    # Headed Chromium passes WB's JS challenge far better than headless and is what
    # unlocks the fast __internal endpoint, so browser mode defaults to headed.
    wb_headless: bool = False
    wb_proxy: str = ""  # optional proxy URL for WB requests (e.g. http://user:pass@host:port)
    # SPA build-version header the __internal endpoint expects; drifts over time.
    wb_spa_version: str = "13.21.4"
    # Concurrent page fetches in browser mode (the __internal endpoint tolerates it
    # with a validated session — this is what makes large pulls fast on one IP).
    wb_concurrency: int = 10
    # Off-category noise filter: "none" | "subject" (keep only WB facet subjects).
    wb_relevance_filter: str = "subject"
    # Over-collect this many extra items when filtering, to offset dropped noise so
    # the run still reaches target (finalize trims back). Ignored when filter is off.
    wb_overfetch: int = 1000
    # Sampling strategy: "naive" | "representative" | "denoised".
    wb_sampling: str = "naive"

    # --- LLM ---
    # Provider when MOCK_LLM=false: "anthropic" or "openai_compat" (Groq/OpenRouter/Ollama).
    llm_provider: str = "anthropic"
    anthropic_api_key: str = ""
    llm_base_url: str = ""  # OpenAI-compatible endpoint, e.g. https://api.groq.com/openai/v1
    llm_api_key: str = ""  # key for the openai_compat provider (e.g. Groq gsk_...)
    llm_model: str = "claude-sonnet-4-6"
    llm_batch_size: int = 50
    llm_concurrency: int = 8  # parallel LLM batch requests (bounded)
    econom_below: float = 15_000.0
    premium_above: float = 50_000.0

    # --- CRM (Bitrix24) ---
    bitrix_webhook_url: str = ""
    bitrix_responsible_id: int = 1

    # --- output ---
    data_dir: str = "data"
    crm_top_n: int = 5

    @property
    def effective_target(self) -> int:
        return self.demo_target if self.demo_mode else self.target_products
