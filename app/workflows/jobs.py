from __future__ import annotations

import asyncio
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from pydantic import BaseModel

from app.core.model_manager import model_manager
from app.schemas.common import JobStatus, JobStatusResponse, JobSubmitResponse

_MAX_JOBS = 256
_CELERY_STATE_MAP: dict[str, JobStatus] = {
    "PENDING": "queued",
    "RECEIVED": "queued",
    "STARTED": "running",
    "RETRY": "running",
    "SUCCESS": "succeeded",
    "FAILURE": "failed",
    "REVOKED": "failed",
}


@dataclass(slots=True)
class JobRecord:
    job_id: str
    task: str
    status: JobStatus
    created_at: datetime
    updated_at: datetime
    result: dict[str, Any] | None = None
    error: str | None = None

    def to_response(self) -> JobStatusResponse:
        return JobStatusResponse(
            job_id=self.job_id,
            task=self.task,
            status=self.status,
            created_at=self.created_at,
            updated_at=self.updated_at,
            result=self.result,
            error=self.error,
        )


def get_celery_app() -> Any | None:
    broker_url = str(getattr(model_manager.settings, "CELERY_BROKER_URL", "") or "").strip()
    if not broker_url:
        return None
    try:
        from celery import Celery
    except Exception:
        return None
    backend = (
        str(getattr(model_manager.settings, "CELERY_RESULT_BACKEND", "") or "").strip()
        or None
    )
    return Celery("ai_learning_service", broker=broker_url, backend=backend)


class BackgroundJobManager:
    def __init__(self, max_jobs: int = _MAX_JOBS) -> None:
        self._max_jobs = max_jobs
        self._jobs: OrderedDict[str, JobRecord] = OrderedDict()
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._celery_tasks: dict[str, str] = {}

    def submit(
        self,
        task_name: str,
        coro_factory: Callable[[], Awaitable[BaseModel | dict[str, Any]]],
        *,
        celery_task_name: str | None = None,
        celery_kwargs: dict[str, Any] | None = None,
    ) -> JobSubmitResponse:
        if celery_task_name:
            celery_app = get_celery_app()
            if celery_app is not None:
                async_result = celery_app.send_task(
                    celery_task_name,
                    kwargs=celery_kwargs or {},
                )
                job_id = str(async_result.id)
                self._celery_tasks[job_id] = task_name
                return JobSubmitResponse(job_id=job_id, task=task_name, status="queued")

        now = datetime.now(timezone.utc)
        job_id = str(uuid4())
        record = JobRecord(
            job_id=job_id,
            task=task_name,
            status="queued",
            created_at=now,
            updated_at=now,
        )
        self._jobs[job_id] = record
        while len(self._jobs) > self._max_jobs:
            oldest_id, _ = self._jobs.popitem(last=False)
            self._tasks.pop(oldest_id, None)

        task = asyncio.create_task(self._runner(record, coro_factory))
        self._tasks[job_id] = task
        return JobSubmitResponse(job_id=job_id, task=task_name, status="queued")

    async def _runner(
        self,
        record: JobRecord,
        coro_factory: Callable[[], Awaitable[BaseModel | dict[str, Any]]],
    ) -> None:
        record.status = "running"
        record.updated_at = datetime.now(timezone.utc)
        try:
            output = await coro_factory()
            if isinstance(output, BaseModel):
                record.result = output.model_dump(mode="json")
            elif isinstance(output, dict):
                record.result = output
            else:
                record.result = {"value": str(output)}
            record.status = "succeeded"
        except Exception as exc:
            record.status = "failed"
            record.error = str(exc) or type(exc).__name__
        finally:
            record.updated_at = datetime.now(timezone.utc)
            self._tasks.pop(record.job_id, None)

    def get(self, job_id: str) -> JobStatusResponse | None:
        record = self._jobs.get(job_id)
        if record is not None:
            return record.to_response()

        task_name = self._celery_tasks.get(job_id)
        if task_name is None:
            return None
        celery_app = get_celery_app()
        if celery_app is None:
            return None
        from celery.result import AsyncResult

        async_result = AsyncResult(job_id, app=celery_app)
        mapped = _CELERY_STATE_MAP.get(str(async_result.state), "queued")
        now = datetime.now(timezone.utc)
        result_payload: dict[str, Any] | None = None
        error_text: str | None = None
        if mapped == "succeeded":
            raw = async_result.result
            result_payload = raw if isinstance(raw, dict) else {"value": str(raw)}
        elif mapped == "failed":
            error_text = str(async_result.result)
        return JobStatusResponse(
            job_id=job_id,
            task=task_name,
            status=mapped,
            created_at=now,
            updated_at=now,
            result=result_payload,
            error=error_text,
        )

    def clear(self) -> None:
        self._jobs.clear()
        self._tasks.clear()
        self._celery_tasks.clear()


job_manager = BackgroundJobManager()

__all__ = ["BackgroundJobManager", "get_celery_app", "job_manager"]
