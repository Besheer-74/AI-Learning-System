import logging

from fastapi import APIRouter

from app.api.common import execute_workflow
from app.schemas.analytics import PerformanceRequest, PerformanceResponse
from app.workflows.performance import analyze_performance

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/analytics", tags=["Analytics"])


@router.post("/performance", response_model=PerformanceResponse)
async def performance(request: PerformanceRequest) -> PerformanceResponse:
    return await execute_workflow(
        logger, "analyzing quiz performance", lambda: analyze_performance(request)
    )
