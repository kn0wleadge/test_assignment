"""curl_cffi transport adapter.

A standard Python HTTP stack (httpx/requests) has a recognizable TLS (JA3/JA4)
and HTTP/2 fingerprint that anti-bot WAFs reject at the handshake — before a
single header is read. ``curl_cffi`` is bound (via CFFI) to *curl-impersonate*,
a curl build that replicates a real Chrome's TLS + HTTP/2 fingerprint, so the
network-layer bot check passes.

This module exposes a thin, httpx-compatible ``.request`` adapter so the existing
:class:`~src.infrastructure.http.client.HttpClient` (retry + AIMD pacing) can use
it as a drop-in transport. ``curl_cffi`` is imported lazily in the factory so the
package — and the offline test suite / CI — never requires the dependency unless
a browser-backed run is actually wired up.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


class CurlCffiClient:
    """httpx-shaped async client backed by a curl_cffi ``AsyncSession``.

    Only the surface the retry loop needs is implemented: ``request`` (returning
    a response with ``status_code`` / ``headers`` / ``json()``) and ``aclose``.
    The Chrome impersonation profile is applied to every request automatically.
    """

    def __init__(self, session: Any, impersonate: str = "chrome124") -> None:
        self._session = session
        self._impersonate = impersonate

    async def request(self, method: str, url: str, **kwargs: Any) -> Any:
        return await self._session.request(method, url, impersonate=self._impersonate, **kwargs)

    async def aclose(self) -> None:
        await self._session.close()


def build_curl_cffi_client(
    impersonate: str = "chrome124",
    proxy: str = "",
    timeout: float = 20.0,
    cookie: str = "",
) -> CurlCffiClient:
    """Create a curl_cffi-backed client (lazy import; needs the ``browser`` extra)."""
    from curl_cffi.requests import AsyncSession

    headers: Mapping[str, str] = {"Cookie": cookie} if cookie else {}
    session = AsyncSession(
        timeout=timeout,
        proxy=proxy or None,
        headers=dict(headers),
    )
    return CurlCffiClient(session, impersonate=impersonate)


def curl_network_errors() -> tuple[type[Exception], ...]:
    """Transport-level curl_cffi exceptions to treat as retryable (lazy import)."""
    from curl_cffi.requests import RequestsError

    return (RequestsError,)
