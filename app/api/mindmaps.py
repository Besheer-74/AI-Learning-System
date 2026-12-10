from __future__ import annotations

import logging

from fastapi import APIRouter, status

from app.api.common import execute_workflow
from app.schemas.mindmap import MindMapRequest, MindMapResponse
from app.workflows.mindmap import generate_mind_map

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/mind-maps", tags=["Mind Maps"])


@router.post("", response_model=MindMapResponse, status_code=status.HTTP_200_OK)
async def create_mind_map(request: MindMapRequest) -> MindMapResponse:
    return await execute_workflow(
        logger,
        "generating mind map",
        lambda: generate_mind_map(request),
    )
