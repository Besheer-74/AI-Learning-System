from __future__ import annotations

from fastapi import APIRouter, HTTPException, status

from app.schemas.common import JobStatusResponse, JobSubmitResponse
from app.schemas.document import YouTubeIngestionRequest
from app.schemas.summary import SummaryRequest
from app.workflows.ingestion import ingest_youtube
from app.workflows.jobs import job_manager
from app.workflows.summary import generate_summary

router = APIRouter(prefix="/jobs", tags=["Jobs"])


@router.post(
    "/ingest/youtube",
    response_model=JobSubmitResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def submit_youtube_ingestion_job(
    request: YouTubeIngestionRequest,
) -> JobSubmitResponse:
    return job_manager.submit(
        "ingest_youtube",
        lambda: ingest_youtube(request),
        celery_task_name="ai_learning_service.ingest_youtube",
        celery_kwargs={"request": request.model_dump(mode="json")},
    )


@router.post(
    "/summaries",
    response_model=JobSubmitResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def submit_summary_job(request: SummaryRequest) -> JobSubmitResponse:
    return job_manager.submit(
        "generate_summary",
        lambda: generate_summary(request),
        celery_task_name="ai_learning_service.generate_summary",
        celery_kwargs={"request": request.model_dump(mode="json")},
    )


@router.get(
    "/{job_id}",
    response_model=JobStatusResponse,
    status_code=status.HTTP_200_OK,
)
async def get_job_status(job_id: str) -> JobStatusResponse:
    record = job_manager.get(job_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
    return record
