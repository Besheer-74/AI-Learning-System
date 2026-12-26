import logging

from fastapi import APIRouter

from app.api.common import execute_workflow
from app.schemas.analytics import (
    LearningPlanRequest,
    LearningPlanResponse,
    PerformanceRequest,
    PerformanceResponse,
)
from app.workflows.learning_plan import generate_learning_plan
from app.workflows.performance import analyze_performance

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/analytics", tags=["Analytics"])


@router.post("/performance", response_model=PerformanceResponse)
async def performance(request: PerformanceRequest) -> PerformanceResponse:
    return await execute_workflow(
        logger, "analyzing quiz performance", lambda: analyze_performance(request)
    )


@router.post(
    "/learning-plan",
    response_model=LearningPlanResponse,
    summary="Build a study schedule from a performance report",
    description=(
        "Pass the complete /analytics/performance response as performance. "
        "Set a start date and either an exam date (excluded) or a duration in days. "
        "The local schedule works offline. Request a language for optional coaching. "
        "Check coaching_status and content_language for the actual result."
    ),
)
async def learning_plan(request: LearningPlanRequest) -> LearningPlanResponse:
    return await execute_workflow(
        logger, "building a learning plan", lambda: generate_learning_plan(request)
    )
