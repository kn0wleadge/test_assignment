"""Mock Bitrix24 CRM server (FastAPI).

Implements just enough of the Bitrix24 ``tasks.task.add`` REST method so the
real ``BitrixCrmClient`` can perform a genuine HTTP REST call offline (wired in
docker-compose). This is the "real REST path without external limits" option.
"""

from __future__ import annotations

import logging

from fastapi import FastAPI, Request

logger = logging.getLogger("mock_crm")

app = FastAPI(title="Mock Bitrix24 CRM")
_state = {"counter": 0}


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/rest/{user_id}/{token}/tasks.task.add.json")
async def add_task(user_id: str, token: str, request: Request) -> dict:
    payload = await request.json()
    fields = payload.get("fields", {})
    _state["counter"] += 1
    task_id = _state["counter"]
    logger.info("mock CRM received task #%s: %s", task_id, fields.get("TITLE"))
    return {
        "result": {"task": {"id": task_id, "title": fields.get("TITLE", "")}},
        "time": {"operating": 0.0},
    }
