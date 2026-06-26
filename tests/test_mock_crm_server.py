"""I7 — mock Bitrix CRM server returns Bitrix-shaped responses."""

from fastapi.testclient import TestClient

from src.mock_crm_server import app

client = TestClient(app)


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_add_task_returns_bitrix_shape_with_incrementing_id():
    body = {"fields": {"TITLE": "T1", "DESCRIPTION": "D"}}

    first = client.post("/rest/1/token/tasks.task.add.json", json=body).json()
    second = client.post("/rest/1/token/tasks.task.add.json", json=body).json()

    assert first["result"]["task"]["title"] == "T1"
    assert int(second["result"]["task"]["id"]) == int(first["result"]["task"]["id"]) + 1
