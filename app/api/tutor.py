from __future__ import annotations

import logging

from fastapi import APIRouter, status

from app.api.common import execute_workflow
from app.schemas.tutor import TutorRequest, TutorResponse
from app.workflows.tutor import ask_tutor

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/tutor", tags=["Tutor"])


@router.post("", response_model=TutorResponse, status_code=status.HTTP_200_OK)
async def tutor_ask(request: TutorRequest) -> TutorResponse:
    return await execute_workflow(
        logger,
        "answering tutor query",
        lambda: ask_tutor(request),
    )
