"""Playwright-backed browser session provider (``SessionProvider`` port).

WB's storefront serves a JS anti-bot challenge (the bare ``498`` page) and only
hands out clearance cookies (``_wbauid``, ``wbx-validation-key``, …) once that JS
runs. A raw HTTP client can't execute it; a real browser can. This provider
drives a headless Chromium to solve the challenge, then returns the resulting
cookie jar so a fast client (curl_cffi) can replay a *trusted* session.

Playwright is imported lazily and every failure degrades to an empty session, so
the dependency is optional and the pipeline never crashes when no browser is
available (e.g. offline CI).
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Iterable, Mapping

from src.domain.models import BrowserSession

logger = logging.getLogger(__name__)

# WB's anti-bot / session cookies; their presence means the JS challenge passed.
# x_wbaas_token is the key clearance token real scrapers replay.
ANTIBOT_COOKIES = ("x_wbaas_token", "_wbauid", "wbx-validation-key", "__wba", "wbauthnew", "___wbu")

# Minimal stealth: hide the headless automation tell-tale before any page JS runs.
_STEALTH_INIT_JS = "Object.defineProperty(navigator, 'webdriver', {get: () => undefined});"


def serialize_cookies(cookies: Iterable[Mapping[str, object]]) -> str:
    """Render Playwright cookie dicts into a ``name=val; name2=val2`` header."""
    return "; ".join(f"{c['name']}={c['value']}" for c in cookies if c.get("name"))


def has_antibot_cookie(cookies: Iterable[Mapping[str, object]]) -> bool:
    """True once at least one known WB anti-bot cookie is present."""
    return any(c.get("name") in ANTIBOT_COOKIES for c in cookies)


class PlaywrightSessionProvider:
    """Primes a WB anti-bot session via headless Chromium.

    Visits the storefront (to trigger the JS challenge and base cookies), then a
    real search page (so the SPA calls search.wb.ru and the full cookie set is
    issued), polling until the anti-bot cookies actually appear.
    """

    def __init__(
        self,
        home_url: str = "https://www.wildberries.ru/",
        search_url: str = "https://www.wildberries.ru/catalog/0/search.aspx?search=смартфоны",
        headless: bool = True,
        settle_ms: int = 12000,
        goto_timeout_ms: int = 45000,
        attempts: int = 2,
        prime_timeout_ms: int = 120000,
    ) -> None:
        self._home_url = home_url
        self._search_url = search_url
        self._headless = headless
        self._settle_ms = settle_ms
        self._goto_timeout_ms = goto_timeout_ms
        self._attempts = attempts
        # Hard watchdog around the whole browser attempt: a headed Chromium can
        # hang outright (no GPU / xvfb), which Playwright's per-goto timeout won't
        # catch. wait_for force-abandons the attempt so the loop can retry/degrade.
        self._prime_timeout_ms = prime_timeout_ms

    async def prime(self) -> BrowserSession:
        for attempt in range(1, self._attempts + 1):
            try:
                session = await asyncio.wait_for(
                    self._prime_with_browser(), timeout=self._prime_timeout_ms / 1000
                )
            except ImportError:  # optional [browser] extra not installed -> degrade
                logger.warning("playwright not installed; running without a browser session")
                return BrowserSession(cookie="")
            except Exception as exc:  # noqa: BLE001 — incl. TimeoutError; degrade
                logger.warning("session priming attempt %d failed (%r)", attempt, exc)
                continue
            if session.cookie:
                return session
            logger.warning("session priming attempt %d got no anti-bot cookie", attempt)
        logger.warning("session priming gave up; continuing without cookies")
        return BrowserSession(cookie="")

    async def _prime_with_browser(self, async_playwright=None) -> BrowserSession:
        # Import lives here (where it's used), so prime() needs no import gate and
        # tests that stub this method never touch the optional dependency. The
        # factory is injectable so the orchestration can be tested with a fake.
        if async_playwright is None:
            from playwright.async_api import async_playwright
        async with async_playwright() as pw:
            browser = await pw.chromium.launch(
                headless=self._headless,
                args=[
                    "--disable-blink-features=AutomationControlled",
                    # Required for Chromium running as root in a container (headed
                    # under xvfb hangs without these); harmless on the host.
                    "--no-sandbox",
                    "--disable-dev-shm-usage",
                    "--disable-gpu",
                ],
            )
            try:
                context = await browser.new_context(
                    locale="ru-RU", viewport={"width": 1366, "height": 768}
                )
                await context.add_init_script(_STEALTH_INIT_JS)
                page = await context.new_page()
                # Homepage is best-effort (it sometimes times out); the search page
                # is what reliably triggers the anti-bot cookie issuance.
                try:
                    await page.goto(
                        self._home_url,
                        wait_until="domcontentloaded",
                        timeout=self._goto_timeout_ms,
                    )
                    await page.wait_for_timeout(self._settle_ms // 3)
                except Exception as exc:  # noqa: BLE001
                    logger.debug("homepage warmup failed (ignored): %r", exc)
                await page.goto(
                    self._search_url,
                    wait_until="domcontentloaded",
                    timeout=self._goto_timeout_ms,
                )
                cookies = await self._wait_for_cookies(context, page)
                user_agent = await page.evaluate("() => navigator.userAgent")
            finally:
                await browser.close()

        cookie = serialize_cookies(cookies)
        names = sorted({str(c.get("name")) for c in cookies})
        logger.info("primed browser session: %d cookies (%s)", len(cookies), ", ".join(names))
        return BrowserSession(cookie=cookie, user_agent=user_agent or "")

    async def _wait_for_cookies(self, context, page) -> list:
        """Poll the cookie jar until anti-bot cookies appear or the budget runs out."""
        cookies: list = []
        for _ in range(max(1, self._settle_ms // 500)):
            await page.wait_for_timeout(500)
            cookies = await context.cookies()
            if has_antibot_cookie(cookies):
                break
        return cookies
