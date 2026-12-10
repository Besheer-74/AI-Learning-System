from __future__ import annotations

from http import HTTPStatus

from app.core.exceptions import AIServiceError
from app.core.prompt_manager import prompt_manager
from app.models.embeddings import embeddings
from app.models.llm import llm
from app.schemas.tutor import TutorContent, TutorRequest, TutorResponse
from app.workflows.common import (
    DEFAULT_MAX_CONTEXT_CHARS,
    assemble_context_and_sources,
    format_missing_chunks_message,
    parse_llm_json,
    retrieve_chunks,
)

_MAX_HISTORY_FOR_PROMPT = 8
_MAX_PREVIOUS_TURN_QUERY_CHARS = 600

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


async def ask_tutor(request: TutorRequest) -> TutorResponse:
    retrieval_query = _build_retrieval_query(request)
    query_vector = await embeddings.aembed(retrieval_query)

    payloads = await retrieve_chunks(
        request.course_id,
        request.document_id,
        query_vector,
        top_k_min=6,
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
    return TutorResponse(reply=reply, sources=sources)
