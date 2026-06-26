"""CRM clients implementing the ``CrmClient`` port.

``BitrixCrmClient`` talks to a Bitrix24 *incoming webhook* (the token is part of
the base URL — that is the authorization) and calls ``tasks.task.add`` via REST.
It never raises on CRM failures: it logs the raw response and returns a
``CrmTaskResult`` so the pipeline degrades gracefully on its final step.

``MockCrmClient`` records tasks in-process and returns success — used for
``MOCK_CRM=true`` runs and tests.
"""

from __future__ import annotations

import logging

from src.domain.models import CrmTask, CrmTaskResult
from src.infrastructure.http.client import HttpClient, HttpClientError

logger = logging.getLogger(__name__)


class BitrixCrmClient:
    """Creates tasks in Bitrix24 via the ``tasks.task.add`` REST method."""

    def __init__(self, http: HttpClient, webhook_url: str, responsible_id: int) -> None:
        self._http = http
        self._base = webhook_url.rstrip("/")
        self._responsible_id = responsible_id

    async def create_task(self, task: CrmTask) -> CrmTaskResult:
        url = f"{self._base}/tasks.task.add.json"
        payload = {
            "fields": {
                "TITLE": task.title,
                "DESCRIPTION": task.description,
                "RESPONSIBLE_ID": self._responsible_id,
            }
        }
        try:
            response = await self._http.post_json(url, json=payload)
        except HttpClientError as exc:
            logger.error("Bitrix task creation failed (transport): %s", exc)
            return CrmTaskResult(ok=False, detail=str(exc))

        logger.info("Bitrix response for %r: %s", task.title, response)
        return self._parse(response)

    @staticmethod
    def _parse(response: object) -> CrmTaskResult:
        if not isinstance(response, dict):
            return CrmTaskResult(ok=False, detail=f"unexpected response: {response!r}")
        if response.get("error"):
            detail = response.get("error_description") or response["error"]
            return CrmTaskResult(ok=False, detail=str(detail))
        task_id = response.get("result", {}).get("task", {}).get("id")
        if task_id is None:
            return CrmTaskResult(ok=False, detail=f"no task id in response: {response!r}")
        return CrmTaskResult(ok=True, task_id=str(task_id))


class MockCrmClient:
    """In-process CRM stub: records created tasks and always succeeds."""

    def __init__(self) -> None:
        self.created: list[CrmTask] = []

    async def create_task(self, task: CrmTask) -> CrmTaskResult:
        self.created.append(task)
        task_id = str(len(self.created))
        logger.info("MockCrmClient created task #%s: %r", task_id, task.title)
        return CrmTaskResult(ok=True, task_id=task_id)
