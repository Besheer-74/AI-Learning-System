from __future__ import annotations

from http import HTTPStatus
from typing import Any

from app.core.exceptions import AIServiceError, ModelOutputError
from app.core.prompt_manager import prompt_manager
from app.models.embeddings import embeddings
from app.models.llm import llm
from app.schemas.quiz import QuizContent, QuizRequest, QuizResponse
from app.workflows.common import (
    DEFAULT_MAX_CONTEXT_CHARS,
    assemble_context_and_sources,
    format_missing_chunks_message,
    parse_llm_json,
    retrieve_chunks,
)

_QUESTION_TYPE_MAP: dict[str, list[str]] = {
    "mcq": ["multiple_choice"],
    "true_false": ["true_false"],
    "mixed": ["multiple_choice", "true_false"],
}


class QuizNotFoundError(AIServiceError):
    status_code = HTTPStatus.NOT_FOUND
    default_message = "No matching course material chunks found for quiz"


def _quiz_output_schema(
    num_questions: int,
    question_types: list[str],
    difficulty: str,
) -> dict[str, Any]:
    schema = QuizContent.model_json_schema()
    questions_schema = schema["properties"]["questions"]
    questions_schema["minItems"] = num_questions
    questions_schema["maxItems"] = num_questions
    question_schema = schema["$defs"]["QuizQuestion"]
    question_schema["properties"]["question_type"]["enum"] = question_types
    question_schema["properties"]["options"]["maxItems"] = 4
    question_schema["properties"]["difficulty"]["enum"] = [difficulty]
    return schema


async def generate_quiz(request: QuizRequest) -> QuizResponse:
    query_vector: list[float] | None = None
    if request.topic is not None:
        query_vector = await embeddings.aembed(request.topic)

    payloads = await retrieve_chunks(
        request.course_id,
        request.document_id,
        query_vector,
    )
    max_chars = min(DEFAULT_MAX_CONTEXT_CHARS, prompt_manager.max_content_chars - 500)
    combined_content, sources, _ = assemble_context_and_sources(
        payloads,
        max_chars=max_chars,
        spread=request.topic is None,
    )

    if not combined_content:
        raise QuizNotFoundError(
            format_missing_chunks_message(
                request.course_id,
                request.document_id,
                request.topic,
            )
        )

    allowed_question_types = _QUESTION_TYPE_MAP[request.question_type]
    output_schema = _quiz_output_schema(
        request.num_questions, allowed_question_types, request.difficulty
    )
    messages = prompt_manager.build_quiz_messages(
        content=combined_content,
        num_questions=request.num_questions,
        difficulty=request.difficulty,
        question_types=allowed_question_types,
        topic_focus=request.topic,
        target_language=request.target_language,
        json_schema=output_schema,
    )

    raw_output = await llm.agenerate(messages, json_schema=output_schema)
    quiz = parse_llm_json(raw_output, QuizContent, label="quiz")
    if len(quiz.questions) != request.num_questions:
        raise ModelOutputError(
            f"Model returned {len(quiz.questions)} questions; "
            f"expected {request.num_questions}"
        )
    if any(question.question_type not in allowed_question_types for question in quiz.questions):
        raise ModelOutputError("Model returned a question type not allowed by the request")
    if any(question.difficulty != request.difficulty for question in quiz.questions):
        raise ModelOutputError("Model returned a question with the wrong difficulty")
    if request.question_type == "mixed" and request.num_questions > 1:
        returned_types = {question.question_type for question in quiz.questions}
        if not set(allowed_question_types).issubset(returned_types):
            raise ModelOutputError(
                "A mixed quiz must contain both multiple-choice and true/false questions"
            )
    return QuizResponse(quiz=quiz, sources=sources)
