from __future__ import annotations

from http import HTTPStatus

from app.core.exceptions import AIServiceError
from app.core.prompt_manager import prompt_manager
from app.models.embeddings import embeddings
from app.models.llm import llm
from app.schemas.summary import SummaryContent, SummaryRequest, SummaryResponse
from app.workflows.common import (
    DEFAULT_MAX_CONTEXT_CHARS,
    assemble_context_and_sources,
    format_missing_chunks_message,
    parse_llm_json,
    retrieve_chunks,
)


class SummaryNotFoundError(AIServiceError):
    status_code = HTTPStatus.NOT_FOUND
    default_message = "No matching course material chunks found for summary"


async def generate_summary(request: SummaryRequest) -> SummaryResponse:
    query_vector: list[float] | None = None
    if request.topic is not None:
        query_vector = await embeddings.aembed(request.topic)

    payloads = await retrieve_chunks(
        request.course_id,
        request.document_id,
        query_vector,
    )
    max_chars = min(DEFAULT_MAX_CONTEXT_CHARS, prompt_manager.max_content_chars - 500)
    combined_content, sources, lecture_title = assemble_context_and_sources(
        payloads,
        max_chars=max_chars,
        spread=request.topic is None,
    )

    if not combined_content:
        raise SummaryNotFoundError(
            format_missing_chunks_message(
                request.course_id,
                request.document_id,
                request.topic,
            )
        )

    messages = prompt_manager.build_summary_messages(
        content=combined_content,
        lecture_title=lecture_title if request.document_id else None,
        course_name=request.course_id,
        detail_level=request.detail_level,
        focus_areas=[request.topic] if request.topic else None,
        target_language=request.target_language,
        json_schema=SummaryContent,
    )

    raw_output = await llm.agenerate(messages, json_schema=SummaryContent)
    summary = parse_llm_json(raw_output, SummaryContent, label="summary")
    return SummaryResponse(summary=summary, sources=sources)
