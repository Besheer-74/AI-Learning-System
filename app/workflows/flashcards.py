from __future__ import annotations

import difflib
import re
from datetime import datetime, timedelta, timezone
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
    FlashcardItem,
    FlashcardRequest,
    FlashcardReviewRequest,
    FlashcardReviewResponse,
    FlashcardsContent,
    FlashcardsResponse,
    NextDueFlashcardRequest,
    NextDueFlashcardResponse,
)
from app.workflows.common import (
    DEFAULT_MAX_CONTEXT_CHARS,
    assemble_context_and_sources,
    format_missing_chunks_message,
    parse_llm_json,
    retrieve_chunks,
)

_LANGUAGE_RE = re.compile(r"^[\w\s\-\(\)]{2,40}$", re.UNICODE)
_NON_WORD_RE = re.compile(r"[^\w\u0600-\u06FF\s]", re.UNICODE)
_WHITESPACE_RE = re.compile(r"\s+")
_LEITNER_INTERVAL_DAYS: dict[int, int] = {1: 1, 2: 2, 3: 4, 4: 7, 5: 14}
_EXISTING_DUP_THRESHOLD = 0.90
_BATCH_DUP_THRESHOLD = 0.92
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
    duplicates_removed = 0
    if request.deduplicate and flashcards.cards:
        unique_cards, duplicates_removed = _deduplicate_cards(
            flashcards.cards, request.existing_fronts
        )
        flashcards.cards = unique_cards
    return FlashcardsResponse(
        flashcards=flashcards,
        sources=sources,
        duplicates_removed=duplicates_removed,
    )


def _normalize_card_text(text: str) -> str:
    lowered = text.lower()
    cleaned = _NON_WORD_RE.sub(" ", lowered)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def _card_similarity(text_a: str, text_b: str) -> float:
    return difflib.SequenceMatcher(None, text_a, text_b).ratio()


def _deduplicate_cards(
    cards: list[FlashcardItem],
    existing_fronts: list[str],
) -> tuple[list[FlashcardItem], int]:
    existing_norms = [
        norm for raw in existing_fronts if (norm := _normalize_card_text(raw))
    ]
    existing_set = set(existing_norms)
    kept: list[FlashcardItem] = []
    kept_norms: list[str] = []
    kept_set: set[str] = set()
    removed = 0

    for card in cards:
        norm = _normalize_card_text(card.front)
        if not norm:
            kept.append(card)
            continue
        is_existing_dup = norm in existing_set or any(
            _card_similarity(norm, prev) >= _EXISTING_DUP_THRESHOLD
            for prev in existing_norms
        )
        is_batch_dup = norm in kept_set or any(
            _card_similarity(norm, prev) >= _BATCH_DUP_THRESHOLD
            for prev in kept_norms
        )
        if is_existing_dup or is_batch_dup:
            removed += 1
            continue
        kept.append(card)
        kept_norms.append(norm)
        kept_set.add(norm)

    return kept, removed


def _as_utc(value: datetime | None) -> datetime:
    if value is None:
        return datetime.now(timezone.utc)
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def review_flashcard(request: FlashcardReviewRequest) -> FlashcardReviewResponse:
    previous_box = request.current_box
    next_box = min(previous_box + 1, 5) if request.correct else 1
    interval_days = _LEITNER_INTERVAL_DAYS[next_box]
    base_time = _as_utc(request.reviewed_at)
    return FlashcardReviewResponse(
        card_id=request.card_id,
        previous_box=previous_box,
        next_box=next_box,
        interval_days=interval_days,
        next_due_at=base_time + timedelta(days=interval_days),
        mastered=next_box == 5,
    )


def select_next_due_flashcard(
    request: NextDueFlashcardRequest,
) -> NextDueFlashcardResponse:
    current_time = _as_utc(request.now)
    box_counts = {box: 0 for box in range(1, 6)}
    due_cards = []
    candidates = []

    for card in request.cards:
        box_counts[card.box] = box_counts.get(card.box, 0) + 1
        due_time = _as_utc(card.next_due_at)
        if due_time <= current_time:
            due_cards.append((card, due_time))
        if request.exclude_card_id is None or card.card_id != request.exclude_card_id:
            candidates.append((card, due_time))

    filtered_due = [
        (card, due_time)
        for card, due_time in due_cards
        if request.exclude_card_id is None or card.card_id != request.exclude_card_id
    ]
    if filtered_due:
        filtered_due.sort(key=lambda item: (item[0].box, item[1], item[0].card_id))
        return NextDueFlashcardResponse(
            card=filtered_due[0][0],
            is_due=True,
            due_count=len(due_cards),
            box_counts=box_counts,
        )

    if candidates:
        candidates.sort(key=lambda item: (item[1], item[0].box, item[0].card_id))
        return NextDueFlashcardResponse(
            card=candidates[0][0],
            is_due=False,
            due_count=len(due_cards),
            box_counts=box_counts,
        )

    return NextDueFlashcardResponse(
        card=None,
        is_due=False,
        due_count=len(due_cards),
        box_counts=box_counts,
    )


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
