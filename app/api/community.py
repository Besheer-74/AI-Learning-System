from __future__ import annotations

import logging

from fastapi import APIRouter, status

from app.api.common import execute_workflow
from app.schemas.community import (
    CommunityQuestionDeleteResponse,
    CommunityQuestionIndexRequest,
    CommunityQuestionIndexResponse,
    DuplicateQuestionsRequest,
    DuplicateQuestionsResponse,
    Label,
    ModerationRequest,
    ModerationResponse,
)
from app.workflows.duplicate_questions import (
    delete_community_question,
    detect_duplicate_questions,
    index_community_question,
)
from app.workflows.moderation import moderate_submission

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/community", tags=["Community"])


@router.post(
    "/questions",
    response_model=CommunityQuestionIndexResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Index a community question for duplicate detection",
)
async def index_question(
    request: CommunityQuestionIndexRequest,
) -> CommunityQuestionIndexResponse:
    return await execute_workflow(
        logger,
        "indexing community question",
        lambda: index_community_question(request),
    )


@router.post(
    "/duplicate-questions",
    response_model=DuplicateQuestionsResponse,
    summary="Detect semantically similar or duplicate community questions",
)
async def duplicate_questions(
    request: DuplicateQuestionsRequest,
) -> DuplicateQuestionsResponse:
    return await execute_workflow(
        logger,
        "detecting duplicate questions",
        lambda: detect_duplicate_questions(request),
    )


@router.delete(
    "/questions/{question_id:path}",
    response_model=CommunityQuestionDeleteResponse,
    summary="Remove a community question from the duplicate-detection index",
)
async def delete_question(
    question_id: Label,
    course_id: Label,
) -> CommunityQuestionDeleteResponse:
    return await execute_workflow(
        logger,
        "deleting community question",
        lambda: delete_community_question(course_id, question_id),
    )


@router.post(
    "/moderate",
    response_model=ModerationResponse,
    summary="Review a community submission before publishing",
    description=(
        "Only approve is eligible for automatic publication. Hold flag_for_review "
        "for a moderator, including when classification is unavailable. "
        "The calling service handles publication and the review queue."
    ),
)
async def moderate(request: ModerationRequest) -> ModerationResponse:
    return await execute_workflow(
        logger, "moderating community content", lambda: moderate_submission(request)
    )
