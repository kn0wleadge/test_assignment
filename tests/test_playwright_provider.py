"""Offline tests for the Playwright provider.

A real Chromium is never launched: the orchestration in ``_prime_with_browser``
takes the ``async_playwright`` factory as an argument, so a fake object graph
stands in and the polling/serialize/close logic is exercised offline. The pure
helpers, the no-browser import-degradation and the retry loop are covered too.
"""

import asyncio
import sys

from src.domain.models import BrowserSession
from src.infrastructure.session.playwright_provider import (
    PlaywrightSessionProvider,
    has_antibot_cookie,
    serialize_cookies,
)


def test_has_antibot_cookie_detects_known_session_cookie():
    assert has_antibot_cookie([{"name": "_wbauid", "value": "1"}])
    assert has_antibot_cookie([{"name": "x"}, {"name": "wbx-validation-key"}])


def test_has_antibot_cookie_false_for_irrelevant_cookies():
    assert not has_antibot_cookie([{"name": "theme"}, {"name": "lang"}])
    assert not has_antibot_cookie([])


def test_serialize_cookies_renders_header_form():
    cookies = [
        {"name": "_wbauid", "value": "123"},
        {"name": "wbx-validation-key", "value": "abc"},
    ]
    assert serialize_cookies(cookies) == "_wbauid=123; wbx-validation-key=abc"


def test_serialize_cookies_skips_nameless_entries():
    cookies = [{"name": "", "value": "x"}, {"name": "ok", "value": "1"}]
    assert serialize_cookies(cookies) == "ok=1"


def test_serialize_empty_is_empty_string():
    assert serialize_cookies([]) == ""


async def test_prime_degrades_when_browser_launch_fails(monkeypatch):
    # Force the browser path to raise; provider must return an empty session.
    provider = PlaywrightSessionProvider()

    async def boom(_self, _factory):
        raise RuntimeError("no chromium")

    monkeypatch.setattr(PlaywrightSessionProvider, "_prime_with_browser", boom)

    session = await provider.prime()

    assert session == BrowserSession(cookie="")


async def test_prime_degrades_when_playwright_not_installed(monkeypatch):
    # Simulate the optional dependency being absent -> ImportError branch.
    monkeypatch.setitem(sys.modules, "playwright.async_api", None)

    session = await PlaywrightSessionProvider().prime()

    assert session == BrowserSession(cookie="")


async def test_prime_retries_then_returns_first_session_with_cookie(monkeypatch):
    calls = {"n": 0}

    async def fake(_self, _factory):
        calls["n"] += 1
        if calls["n"] == 1:
            return BrowserSession(cookie="")  # first attempt: no anti-bot cookie
        return BrowserSession(cookie="x_wbaas_token=ok", user_agent="UA")

    monkeypatch.setattr(PlaywrightSessionProvider, "_prime_with_browser", fake)

    session = await PlaywrightSessionProvider(attempts=3).prime()

    assert session.cookie == "x_wbaas_token=ok"
    assert calls["n"] == 2  # stopped as soon as a cookie was obtained


async def test_prime_times_out_on_hung_browser(monkeypatch):
    # A headed Chromium can hang outright; the watchdog must abandon the attempt
    # instead of blocking forever, then degrade to an empty session.
    async def hang(_self, _factory):
        await asyncio.sleep(30)  # far longer than the timeout below
        return BrowserSession(cookie="x_wbaas_token=never")

    monkeypatch.setattr(PlaywrightSessionProvider, "_prime_with_browser", hang)
    provider = PlaywrightSessionProvider(attempts=1, prime_timeout_ms=50)

    session = await provider.prime()

    assert session == BrowserSession(cookie="")  # timed out -> degraded, no hang


async def test_prime_gives_up_after_all_attempts(monkeypatch):
    calls = {"n": 0}

    async def fake(_self, _factory):
        calls["n"] += 1
        return BrowserSession(cookie="")

    monkeypatch.setattr(PlaywrightSessionProvider, "_prime_with_browser", fake)

    session = await PlaywrightSessionProvider(attempts=2).prime()

    assert session == BrowserSession(cookie="")
    assert calls["n"] == 2  # honored the attempt budget


# ---------- _prime_with_browser orchestration over a fake Playwright graph ----------


def _fake_playwright(cookies, ua="UA/1.0", fail_substr=None):
    """Build a fake async_playwright factory + handles to assert against."""

    class _Page:
        def __init__(self):
            self.goto_calls: list[str] = []

        async def goto(self, url, **_kw):
            self.goto_calls.append(url)
            if fail_substr and fail_substr in url:
                raise RuntimeError("goto failed")

        async def wait_for_timeout(self, _ms):
            return None

        async def evaluate(self, _js):
            return ua

    class _Context:
        def __init__(self, page):
            self._page = page
            self.init_scripts: list[str] = []

        async def add_init_script(self, js):
            self.init_scripts.append(js)

        async def new_page(self):
            return self._page

        async def cookies(self):
            return cookies

    class _Browser:
        def __init__(self, context):
            self._context = context
            self.closed = False

        async def new_context(self, **_kw):
            return self._context

        async def close(self):
            self.closed = True

    class _Chromium:
        def __init__(self, browser):
            self._browser = browser
            self.launch_kwargs = None

        async def launch(self, **kw):
            self.launch_kwargs = kw
            return self._browser

    class _PW:
        def __init__(self, chromium):
            self.chromium = chromium

    page = _Page()
    browser = _Browser(_Context(page))
    pw = _PW(_Chromium(browser))

    class _Factory:
        def __call__(self):
            return self

        async def __aenter__(self):
            return pw

        async def __aexit__(self, *_a):
            return False

    return _Factory(), browser, page


async def test_prime_with_browser_serializes_cookies_and_closes(monkeypatch):
    cookies = [{"name": "x_wbaas_token", "value": "tok"}, {"name": "_wbauid", "value": "u1"}]
    factory, browser, page = _fake_playwright(cookies, ua="Chrome-UA")
    provider = PlaywrightSessionProvider(
        home_url="http://home", search_url="http://search", settle_ms=1000
    )

    session = await provider._prime_with_browser(factory)

    assert session.cookie == "x_wbaas_token=tok; _wbauid=u1"
    assert session.user_agent == "Chrome-UA"
    assert "http://search" in page.goto_calls
    assert browser.closed  # closed in the finally block


async def test_prime_with_browser_ignores_homepage_failure():
    cookies = [{"name": "x_wbaas_token", "value": "t"}]
    factory, browser, _page = _fake_playwright(cookies, fail_substr="home")
    provider = PlaywrightSessionProvider(
        home_url="http://home", search_url="http://search", settle_ms=1000
    )

    session = await provider._prime_with_browser(factory)

    assert session.cookie == "x_wbaas_token=t"  # search ran despite homepage timing out
    assert browser.closed
