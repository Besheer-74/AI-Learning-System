from __future__ import annotations

import re
from http import HTTPStatus

from app.core.exceptions import AIServiceError, PromptInputError
from app.core.prompt_manager import (
    IRONCLAD_JSON_RULES,
    SECURITY_BOUNDARY_RULES,
    STRICT_GROUNDING_RULES,
    prompt_manager,
)
from app.models.embeddings import embeddings
from app.models.llm import llm
from app.schemas.flashcards import (
    ExplainCardContent,
    ExplainCardRequest,
    ExplainCardResponse,
    FlashcardRequest,
    FlashcardsContent,
    FlashcardsResponse,
)
from app.workflows.common import (
    DEFAULT_MAX_CONTEXT_CHARS,
    assemble_context_and_sources,
    format_missing_chunks_message,
    parse_llm_json,
    retrieve_chunks,
)

_LANGUAGE_RE = re.compile(r"^[\w\s\-\(\)]{2,40}$", re.UNICODE)
_EXTRA_CARD_FIELD_GUIDANCE = (
    "\n\nADDITIONAL FLASHCARD FIELD RULES:\n"
    "For every item in 'cards', populate:\n"
    "- 'hint': a concise, helpful recall nudge without giving away 'back'.\n"
    "- 'difficulty': exactly one of 'easy', 'medium', or 'hard'.\n"
    "- 'category': concise concept type (e.g., 'Definition', 'Formula', 'Concept', or 'Comparison').\n"
    "- 'source_reference': the exact source label from the matching '[Source: ...]' header in <content>, or null if unavailable.\n"
    "- 'tags': relevant concise topic tags strictly grounded in <content>."
)


class FlashcardNotFoundError(AIServiceError):
    status_code = HTTPStatus.NOT_FOUND
    default_message = "No matching course material chunks found for flashcards"


def _build_explain_messages(
    request: ExplainCardRequest,
    context: str,
) -> list[dict[str, str]]:
    if request.target_language is not None:
        if not _LANGUAGE_RE.match(request.target_language):
            raise PromptInputError(
                "Invalid target_language (use a plain language name like 'Arabic')."
            )
        language_rule = (
            "MULTILINGUAL CONSISTENCY RULE:\n"
            f"Write all human-readable string values strictly in {request.target_language}. "
            "Keep all JSON property keys in exact English as specified in <output_schema>. "
            "Preserve mathematical notation, code literals, and technical identifiers."
        )
    else:
        language_rule = (
            "MULTILINGUAL CONSISTENCY RULE:\n"
            "Detect the primary natural language of <flashcard_front>, <flashcard_back>, and <context> "
            "(for example, Arabic or English) and write all human-readable JSON string values in that language. "
            "Keep JSON property keys in English as defined in <output_schema>."
        )

    schema_str = prompt_manager.serialize_schema(ExplainCardContent)
    system_prompt = "\n\n".join(
        [
            (
                "ROLE:\n"
                "You are an expert, supportive AI Course Tutor helping a student deeply understand a study flashcard.\n\n"
                "EXPLANATION AND EXAMPLE RULES:\n"
                "1. Provide a deeper, clearer pedagogical 'explanation' of why the flashcard concept works, "
                "connecting it strictly to the evidence inside <context>.\n"
                "2. Provide a concrete, relatable practical 'example' grounded in <context> (or a simple illustrative "
                "walkthrough of the concept from <context>).\n"
                "3. Do NOT fabricate facts, formulas, or external claims absent from <context>."
            ),
            SECURITY_BOUNDARY_RULES,
            STRICT_GROUNDING_RULES,
            language_rule,
            IRONCLAD_JSON_RULES,
            (
                "REQUIRED JSON OUTPUT SCHEMA:\n"
                "Your JSON response MUST conform strictly to the following JSON Schema:\n"
                f"<output_schema>\n{schema_str}\n</output_schema>"
            ),
        ]
    )

    sanitized_context = prompt_manager.sanitize_xml_content(context, "context")
    sanitized_front = prompt_manager.sanitize_xml_content(request.front, "flashcard_front")
    sanitized_back = prompt_manager.sanitize_xml_content(request.back, "flashcard_back")
    user_prompt = (
        f"<context>\n{sanitized_context}\n</context>\n\n"
        f"<flashcard_front>\n{sanitized_front}\n</flashcard_front>\n\n"
        f"<flashcard_back>\n{sanitized_back}\n</flashcard_back>"
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


async def generate_flashcards(request: FlashcardRequest) -> FlashcardsResponse:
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
        include_source_header=True,
    )

    if not combined_content:
        raise FlashcardNotFoundError(
            format_missing_chunks_message(
                request.course_id,
                request.document_id,
                request.topic,
            )
        )

    messages = prompt_manager.build_flashcards_messages(
        content=combined_content,
        num_cards=request.num_cards,
        difficulty=request.difficulty,
        topic_tags=[request.topic] if request.topic else None,
        target_language=request.target_language,
        json_schema=FlashcardsContent,
    )
    messages[0]["content"] += _EXTRA_CARD_FIELD_GUIDANCE

    raw_output = await llm.agenerate(messages, json_schema=FlashcardsContent)
    flashcards = parse_llm_json(raw_output, FlashcardsContent, label="flashcards")
    return FlashcardsResponse(flashcards=flashcards, sources=sources)


async def explain_flashcard(request: ExplainCardRequest) -> ExplainCardResponse:
    query_vector = await embeddings.aembed(f"{request.front} {request.back}")
    payloads = await retrieve_chunks(
        request.course_id,
        request.document_id,
        query_vector,
    )
    max_chars = min(DEFAULT_MAX_CONTEXT_CHARS, prompt_manager.max_content_chars - 500)
    combined_content, sources, _ = assemble_context_and_sources(
        payloads,
        max_chars=max_chars,
        include_source_header=True,
    )

    if not combined_content:
        raise FlashcardNotFoundError(
            format_missing_chunks_message(
                request.course_id,
                request.document_id,
            )
        )

    messages = _build_explain_messages(request, combined_content)
    raw_output = await llm.agenerate(messages, json_schema=ExplainCardContent)
    parsed = parse_llm_json(
        raw_output, ExplainCardContent, label="flashcard explanation"
    )
    return ExplainCardResponse(
        explanation=parsed.explanation,
        example=parsed.example,
        sources=sources,
    )
