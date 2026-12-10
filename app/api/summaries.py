from __future__ import annotations

import logging

from fastapi import APIRouter, status

from app.api.common import execute_workflow
from app.schemas.summary import SummaryRequest, SummaryResponse
from app.workflows.summary import generate_summary

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/summaries", tags=["Summaries"])


@router.post("", response_model=SummaryResponse, status_code=status.HTTP_200_OK)
async def create_summary(request: SummaryRequest) -> SummaryResponse:
    return await execute_workflow(
        logger,
        "generating summary",
        lambda: generate_summary(request),
    )
