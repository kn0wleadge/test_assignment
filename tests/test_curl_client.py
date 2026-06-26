"""CurlCffiClient adapter — offline unit tests with a fake curl_cffi session.

The real curl_cffi dependency is never imported here: the adapter only wraps a
session object, so a fake stands in and the suite stays offline / CI-safe. The
factory's lazy import is exercised by injecting a fake ``curl_cffi`` module into
``sys.modules`` so the native dependency is never actually loaded.
"""

import sys
import types

from src.infrastructure.http import curl_client
from src.infrastructure.http.curl_client import CurlCffiClient


class FakeAsyncSession:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, dict]] = []
        self.closed = False

    async def request(self, method: str, url: str, **kwargs):
        self.calls.append((method, url, kwargs))
        return f"resp:{method}:{url}"

    async def close(self) -> None:
        self.closed = True


async def test_request_applies_impersonate_profile_and_passes_through_kwargs():
    session = FakeAsyncSession()
    client = CurlCffiClient(session, impersonate="chrome124")

    result = await client.request("GET", "https://x", params={"a": 1}, headers={"H": "v"})

    assert result == "resp:GET:https://x"
    _, _, kwargs = session.calls[0]
    assert kwargs["impersonate"] == "chrome124"  # Chrome TLS/HTTP2 fingerprint applied
    assert kwargs["params"] == {"a": 1}
    assert kwargs["headers"] == {"H": "v"}


async def test_aclose_closes_underlying_session():
    session = FakeAsyncSession()
    client = CurlCffiClient(session)

    await client.aclose()

    assert session.closed


# ---------- factory + lazy import (fake curl_cffi injected, never the real one) ----------


class _FakeSessionCtor:
    """Records the kwargs build_curl_cffi_client passes to AsyncSession(...)."""

    instances: list = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        _FakeSessionCtor.instances.append(self)

    async def close(self):  # pragma: no cover - not exercised here
        pass


class _FakeRequestsError(Exception):
    pass


def _install_fake_curl_cffi(monkeypatch):
    requests_mod = types.ModuleType("curl_cffi.requests")
    requests_mod.AsyncSession = _FakeSessionCtor
    requests_mod.RequestsError = _FakeRequestsError
    pkg = types.ModuleType("curl_cffi")
    pkg.requests = requests_mod
    monkeypatch.setitem(sys.modules, "curl_cffi", pkg)
    monkeypatch.setitem(sys.modules, "curl_cffi.requests", requests_mod)
    _FakeSessionCtor.instances.clear()


def test_build_curl_cffi_client_wires_session_options(monkeypatch):
    _install_fake_curl_cffi(monkeypatch)

    client = curl_client.build_curl_cffi_client(
        impersonate="chrome131", proxy="http://user:pass@host:8080", timeout=5.0, cookie="a=b; c=d"
    )

    assert isinstance(client, CurlCffiClient)
    assert client._impersonate == "chrome131"
    session = _FakeSessionCtor.instances[-1]
    assert session.kwargs["timeout"] == 5.0
    assert session.kwargs["proxy"] == "http://user:pass@host:8080"
    assert session.kwargs["headers"] == {"Cookie": "a=b; c=d"}


def test_build_curl_cffi_client_defaults_no_proxy_no_cookie(monkeypatch):
    _install_fake_curl_cffi(monkeypatch)

    curl_client.build_curl_cffi_client()

    session = _FakeSessionCtor.instances[-1]
    assert session.kwargs["proxy"] is None  # empty proxy -> None (curl_cffi expects None)
    assert session.kwargs["headers"] == {}  # no cookie -> no Cookie header


def test_curl_network_errors_exposes_requests_error(monkeypatch):
    _install_fake_curl_cffi(monkeypatch)

    assert curl_client.curl_network_errors() == (_FakeRequestsError,)
