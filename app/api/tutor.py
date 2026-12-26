from __future__ import annotations

import logging

from fastapi import APIRouter, status
from fastapi.responses import StreamingResponse

from app.api.common import execute_workflow
from app.schemas.tutor import TutorRequest, TutorResponse
from app.workflows.tutor import ask_tutor, prepare_tutor_stream, stream_tutor_sse

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/tutor", tags=["Tutor"])


@router.post("", response_model=TutorResponse, status_code=status.HTTP_200_OK)
async def tutor_ask(request: TutorRequest) -> TutorResponse:
    return await execute_workflow(
        logger,
        "answering tutor query",
        lambda: ask_tutor(request),
    )


@router.post("/stream", status_code=status.HTTP_200_OK)
async def tutor_stream(request: TutorRequest) -> StreamingResponse:
    messages, sources, used_summary, reranked, fallback_message = await execute_workflow(
        logger,
        "preparing tutor stream",
        lambda: prepare_tutor_stream(request),
    )
    return StreamingResponse(
        stream_tutor_sse(messages, sources, used_summary, reranked, fallback_message),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
        },
    )
