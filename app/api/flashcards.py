from __future__ import annotations

import logging

from fastapi import APIRouter, status

from app.api.common import execute_workflow
from app.schemas.flashcards import (
    ExplainCardRequest,
    ExplainCardResponse,
    FlashcardRequest,
    FlashcardsResponse,
)
from app.workflows.flashcards import explain_flashcard, generate_flashcards

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/flashcards", tags=["Flashcards"])


@router.post("", response_model=FlashcardsResponse, status_code=status.HTTP_200_OK)
async def create_flashcards(request: FlashcardRequest) -> FlashcardsResponse:
    return await execute_workflow(
        logger,
        "generating flashcards",
        lambda: generate_flashcards(request),
    )


@router.post("/explain", response_model=ExplainCardResponse, status_code=status.HTTP_200_OK)
async def explain_card(request: ExplainCardRequest) -> ExplainCardResponse:
    return await execute_workflow(
        logger,
        "explaining flashcard",
        lambda: explain_flashcard(request),
    )
