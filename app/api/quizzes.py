from __future__ import annotations

import logging

from fastapi import APIRouter, status

from app.api.common import execute_workflow
from app.schemas.quiz import QuizRequest, QuizResponse
from app.workflows.quiz import generate_quiz

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/quizzes", tags=["Quizzes"])


@router.post("", response_model=QuizResponse, status_code=status.HTTP_200_OK)
async def create_quiz(request: QuizRequest) -> QuizResponse:
    return await execute_workflow(
        logger,
        "generating quiz",
        lambda: generate_quiz(request),
    )
