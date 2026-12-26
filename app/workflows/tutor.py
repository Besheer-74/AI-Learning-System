from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator
from http import HTTPStatus

from app.core.exceptions import AIServiceError
from app.core.model_manager import model_manager
from app.core.prompt_manager import prompt_manager
from app.models.embeddings import embeddings
from app.models.llm import llm
from app.rag.retriever import hybrid_rrf_rerank, reranker
from app.schemas.tutor import TutorContent, TutorRequest, TutorResponse
from app.workflows.common import (
    DEFAULT_MAX_CONTEXT_CHARS,
    assemble_context_and_sources,
    fetch_course_summary,
    format_missing_chunks_message,
    parse_llm_json,
    retrieve_chunks_scored,
)

_MAX_HISTORY_FOR_PROMPT = 8
_MAX_PREVIOUS_TURN_QUERY_CHARS = 600
_CANDIDATE_TOP_K = 8
_RERANK_TOP_K = 6
_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")

_MODE_INSTRUCTIONS: dict[str, str] = {
    "direct": (
        "TUTORING STYLE (DIRECT):\n"
        "Give a clear, direct, step-by-step pedagogical explanation grounded strictly in <context> "
        "with inline [Source N] citations."
    ),
    "socratic": (
        "TUTORING STYLE (SOCRATIC):\n"
        "Guide the student step-by-step using targeted leading hints and reflective questions "
        "grounded in <context> so they actively arrive at the reasoning themselves while staying "
        "anchored to verified course facts and inline [Source N] citations."
    ),
    "exam_prep": (
        "TUTORING STYLE (EXAM PREP):\n"
        "Focus on exam readiness by highlighting testable definitions, key formulas, common pitfalls, "
        "and high-yield distinctions strictly grounded in <context> with inline [Source N] citations."
    ),
}

_STRUCTURED_FIELD_RULES = (
    "STRUCTURED TUTOR OUTPUT FIELDS:\n"
    "- 'answer': clear, step-by-step pedagogical response grounded strictly in <context> using "
    "inline [Source N] citations matching the source headers in <context>.\n"
    "- 'key_points': 2 to 4 concise takeaways or formulas supported by <context>.\n"
    "- 'follow_up_questions': 2 to 3 smart follow-up questions the student can ask next to deepen "
    "understanding of the lecture material.\n"
    "- 'grounded_in_material': set to true when <context> contains sufficient evidence to answer "
    "the question; if the student's question is outside the provided <context>, set "
    "grounded_in_material to false and politely explain in 'answer' what information is missing "
    "from the provided course materials instead of guessing or hallucinating."
)


class TutorNotFoundError(AIServiceError):
    status_code = HTTPStatus.NOT_FOUND
    default_message = "No matching course material chunks found for tutor query"


def _insufficient_info_message(request: TutorRequest) -> str:
    lang = (request.target_language or "").strip().lower()
    use_arabic = lang in {"ar", "arabic"} or (
        not lang and bool(_ARABIC_RE.search(request.question))
    )
    if use_arabic:
        return (
            "عذرًا، المواد المرفوعة لهذا المقرر لا تحتوي على معلومات كافية "
            "للإجابة عن سؤالك بدقة."
        )
    return (
        "The provided course materials do not contain enough information "
        "to answer your question accurately."
    )


def _build_retrieval_query(request: TutorRequest) -> str:
    last_user_msg = next(
        (
            msg.content
            for msg in reversed(request.chat_history)
            if msg.role == "user" and msg.content
        ),
        None,
    )
    if last_user_msg:
        return f"{last_user_msg[:_MAX_PREVIOUS_TURN_QUERY_CHARS]}\n{request.question}"
    return request.question


async def _prepare_tutor_context(
    request: TutorRequest,
) -> tuple[str | None, list[str], bool, bool, bool]:
    retrieval_query = _build_retrieval_query(request)
    query_vector = await embeddings.aembed(retrieval_query)

    scored = await retrieve_chunks_scored(
        request.course_id,
        request.document_id,
        query_vector,
        top_k_min=_CANDIDATE_TOP_K,
    )
    if not scored:
        raise TutorNotFoundError(
            format_missing_chunks_message(
                request.course_id,
                request.document_id,
            )
        )

    numeric_scores = [score for _, score in scored if score is not None]
    threshold = float(getattr(model_manager.settings, "TUTOR_CONFIDENCE_THRESHOLD", 0.30))
    if numeric_scores and max(numeric_scores) < threshold:
        return None, [], False, False, False

    payloads = [payload for payload, _ in scored]
    payloads = hybrid_rrf_rerank(retrieval_query, payloads)

    was_reranked = False
    should_rerank = (
        request.use_reranker if request.use_reranker is not None else reranker.is_enabled()
    )
    if should_rerank and payloads:
        payloads, was_reranked = await reranker.arerank(
            retrieval_query, payloads, top_k=_RERANK_TOP_K
        )

    max_chars = min(DEFAULT_MAX_CONTEXT_CHARS, prompt_manager.max_content_chars - 500)
    combined_content, sources, _ = assemble_context_and_sources(
        payloads,
        max_chars=max_chars,
        numbered_sources=True,
    )

    if not combined_content:
        raise TutorNotFoundError(
            format_missing_chunks_message(
                request.course_id,
                request.document_id,
            )
        )

    used_summary = False
    if request.include_summary:
        course_summary = await fetch_course_summary(request.course_id)
        if course_summary:
            summary_block = f"[Course Summary]\n{course_summary}\n\n"
            remaining = max(0, max_chars - len(summary_block))
            combined_content = f"{summary_block}{combined_content[:remaining].rstrip()}"
            used_summary = True

    return combined_content, sources, used_summary, was_reranked, True


async def ask_tutor(request: TutorRequest) -> TutorResponse:
    combined_content, sources, used_summary, was_reranked, grounded = (
        await _prepare_tutor_context(request)
    )
    if not grounded or combined_content is None:
        return TutorResponse(
            reply=TutorContent(
                answer=_insufficient_info_message(request),
                key_points=[],
                follow_up_questions=[],
                grounded_in_material=False,
            ),
            sources=[],
            used_summary=False,
            reranked=False,
        )

    messages = prompt_manager.build_tutor_messages(
        student_query=request.question,
        context=combined_content,
        chat_history=[
            {"role": msg.role, "content": msg.content}
            for msg in request.chat_history
        ],
        course_name=request.course_id,
        citation_format="[Source N]",
        max_history_messages=_MAX_HISTORY_FOR_PROMPT,
        include_history_as_turns=False,
        target_language=request.target_language,
        json_schema=TutorContent,
    )
    messages[0]["content"] = "\n\n".join(
        [
            messages[0]["content"],
            _MODE_INSTRUCTIONS[request.mode],
            _STRUCTURED_FIELD_RULES,
        ]
    )

    raw_output = await llm.agenerate(messages, json_schema=TutorContent)
    reply = parse_llm_json(raw_output, TutorContent, label="tutor")
    return TutorResponse(
        reply=reply,
        sources=sources,
        used_summary=used_summary,
        reranked=was_reranked,
    )


async def prepare_tutor_stream(
    request: TutorRequest,
) -> tuple[list[dict[str, str]] | None, list[str], bool, bool, str | None]:
    combined_content, sources, used_summary, was_reranked, grounded = (
        await _prepare_tutor_context(request)
    )
    if not grounded or combined_content is None:
        return None, [], False, False, _insufficient_info_message(request)

    messages = prompt_manager.build_tutor_messages(
        student_query=request.question,
        context=combined_content,
        chat_history=[
            {"role": msg.role, "content": msg.content}
            for msg in request.chat_history
        ],
        course_name=request.course_id,
        citation_format="[Source N]",
        max_history_messages=_MAX_HISTORY_FOR_PROMPT,
        include_history_as_turns=False,
        target_language=request.target_language,
        json_schema=None,
    )
    messages[0]["content"] = "\n\n".join(
        [
            messages[0]["content"],
            _MODE_INSTRUCTIONS[request.mode],
        ]
    )
    return messages, sources, used_summary, was_reranked, None


def _sse_event(event: str, payload: dict[str, object]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


async def stream_tutor_sse(
    messages: list[dict[str, str]] | None,
    sources: list[str],
    used_summary: bool,
    reranked: bool,
    fallback_message: str | None = None,
) -> AsyncIterator[str]:
    yield _sse_event(
        "meta",
        {
            "sources": sources,
            "used_summary": used_summary,
            "reranked": reranked,
            "grounded_in_material": fallback_message is None,
        },
    )
    if fallback_message is not None or messages is None:
        if fallback_message:
            yield _sse_event("token", {"token": fallback_message})
        yield _sse_event("done", {"done": True})
        return
    try:
        async for chunk in llm.astream(messages):
            if chunk:
                yield _sse_event("token", {"token": chunk})
    except AIServiceError as exc:
        yield _sse_event("error", {"detail": exc.message})
        return
    except Exception as exc:
        yield _sse_event("error", {"detail": str(exc)})
        return
    yield _sse_event("done", {"done": True})
