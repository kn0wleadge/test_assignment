"""I5 — CRM clients (Bitrix24 REST + in-process mock). RED first."""

import httpx
import respx

from src.domain.models import CrmTask
from src.infrastructure.crm.bitrix import BitrixCrmClient, MockCrmClient
from src.infrastructure.http.client import HttpClient, RetryConfig

WEBHOOK = "https://portal.bitrix24.ru/rest/1/token123/"


def _http() -> HttpClient:
    return HttpClient(
        httpx.AsyncClient(),
        retry=RetryConfig(max_retries=1),
        sleep=lambda _d: _noop(),
        rng=lambda: 0.5,
    )


async def _noop():
    return None


def _task() -> CrmTask:
    return CrmTask(title="T", description="D")


# ---------- BitrixCrmClient ----------


@respx.mock
async def test_bitrix_create_task_success():
    route = respx.post(f"{WEBHOOK}tasks.task.add.json").mock(
        return_value=httpx.Response(200, json={"result": {"task": {"id": 42}}})
    )
    client = BitrixCrmClient(_http(), webhook_url=WEBHOOK, responsible_id=7)

    result = await client.create_task(_task())

    assert result.ok is True
    assert result.task_id == "42"
    sent = route.calls.last.request
    assert b"RESPONSIBLE_ID" in sent.content


@respx.mock
async def test_bitrix_create_task_api_error():
    respx.post(f"{WEBHOOK}tasks.task.add.json").mock(
        return_value=httpx.Response(200, json={"error": "ERROR", "error_description": "bad token"})
    )
    client = BitrixCrmClient(_http(), webhook_url=WEBHOOK, responsible_id=7)

    result = await client.create_task(_task())

    assert result.ok is False
    assert result.task_id is None
    assert "bad token" in result.detail


@respx.mock
async def test_bitrix_create_task_http_failure_is_graceful():
    respx.post(f"{WEBHOOK}tasks.task.add.json").mock(return_value=httpx.Response(500))
    client = BitrixCrmClient(_http(), webhook_url=WEBHOOK, responsible_id=7)

    result = await client.create_task(_task())

    assert result.ok is False  # did not raise, pipeline can continue


@respx.mock
async def test_bitrix_normalizes_webhook_without_trailing_slash():
    route = respx.post(f"{WEBHOOK}tasks.task.add.json").mock(
        return_value=httpx.Response(200, json={"result": {"task": {"id": 1}}})
    )
    client = BitrixCrmClient(_http(), webhook_url=WEBHOOK.rstrip("/"), responsible_id=7)

    await client.create_task(_task())

    assert route.called


# ---------- MockCrmClient ----------


async def test_mock_crm_records_and_succeeds():
    client = MockCrmClient()

    result = await client.create_task(_task())

    assert result.ok is True
    assert result.task_id is not None
    assert client.created == [_task()]
