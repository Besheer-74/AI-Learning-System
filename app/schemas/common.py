from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

JobStatus = Literal["queued", "running", "succeeded", "failed"]


class JobSubmitResponse(BaseModel):
    job_id: str
    task: str
    status: JobStatus = "queued"


class JobStatusResponse(BaseModel):
    job_id: str
    task: str
    status: JobStatus
    created_at: datetime
    updated_at: datetime
    result: dict[str, Any] | None = None
    error: str | None = None
