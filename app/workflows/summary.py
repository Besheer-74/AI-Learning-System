from __future__ import annotations

import asyncio
from http import HTTPStatus

from app.core.exceptions import AIServiceError
from app.core.model_manager import model_manager
from app.core.prompt_manager import prompt_manager
from app.models.embeddings import embeddings
from app.models.llm import llm
from app.schemas.summary import SummaryContent, SummaryRequest, SummaryResponse
from app.workflows.common import (
    DEFAULT_MAX_CONTEXT_CHARS,
    assemble_context_and_sources,
    extract_chunk_text,
    extract_source_reference,
    format_missing_chunks_message,
    parse_llm_json,
    retrieve_chunks,
    store_course_summary,
)


class SummaryNotFoundError(AIServiceError):
    status_code = HTTPStatus.NOT_FOUND
    default_message = "No matching course material chunks found for summary"


def _split_summary_windows(
    text: str,
    window_chars: int,
    overlap_chars: int,
    max_windows: int,
) -> list[str]:
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= window_chars:
        return [cleaned]

    windows: list[str] = []
    start = 0
    total = len(cleaned)
    while start < total and len(windows) < max_windows:
        end = min(start + window_chars, total)
        if end < total:
            boundary = cleaned.rfind(" ", start + window_chars // 2, end)
            if boundary > start:
                end = boundary
        piece = cleaned[start:end].strip()
        if piece:
            windows.append(piece)
        if end >= total:
            break
        start = max(end - overlap_chars, start + 1)
    return windows


def _collect_full_text_and_sources(payloads: list[dict[str, object]]) -> tuple[str, list[str], str | None]:
    texts: list[str] = []
    sources_map: dict[str, None] = {}
    lecture_title: str | None = None
    for payload in payloads:
        text = extract_chunk_text(payload)
        if not text:
            continue
        texts.append(text)
        if lecture_title is None:
            raw_title = (
                payload.get("title")
                or payload.get("document_name")
                or payload.get("filename")
                or payload.get("file_name")
            )
            if raw_title is not None and str(raw_title).strip():
                lecture_title = str(raw_title).strip()
        source_ref = extract_source_reference(payload)
        if source_ref is not None:
            sources_map[source_ref] = None
    return "\n\n---\n\n".join(texts), list(sources_map.keys()), lecture_title


async def _map_window(
    window: str,
    target_language: str | None,
    semaphore: asyncio.Semaphore,
    summary_model: str | None = None,
) -> str:
    language_clause = (
        f"Write the bullet points strictly in {target_language}."
        if target_language
        else "Write the bullet points in the same language as the excerpt."
    )
    safe_window = prompt_manager.sanitize_xml_content(window, "content")
    messages = [
        {
            "role": "system",
            "content": (
                "Extract concise, factual bullet points from <content>: core concepts, "
                "definitions, formulas, and key takeaways. Do not add external facts. "
                f"{language_clause}"
            ),
        },
        {
            "role": "user",
            "content": f"<content>\n{safe_window}\n</content>",
        },
    ]
    call_kwargs: dict[str, object] = {"temperature": 0.1}
    if summary_model is not None:
        call_kwargs["model"] = summary_model
    async with semaphore:
        return (await llm.agenerate(messages, **call_kwargs)).strip()


def _format_summary_for_storage(summary: SummaryContent) -> str:
    parts = [summary.title, summary.overview]
    for item in summary.key_concepts:
        parts.append(f"{item.concept}: {item.explanation}")
    for takeaway in summary.takeaways:
        parts.append(takeaway)
    return "\n".join(part.strip() for part in parts if part and part.strip())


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
    full_text, all_sources, full_title = _collect_full_text_and_sources(payloads)

    if not full_text:
        raise SummaryNotFoundError(
            format_missing_chunks_message(
                request.course_id,
                request.document_id,
                request.topic,
            )
        )

    trigger_chars = int(getattr(model_manager.settings, "MAP_REDUCE_TRIGGER_CHARS", max_chars))
    window_chars = int(getattr(model_manager.settings, "MAP_REDUCE_WINDOW_CHARS", 2400))
    overlap_chars = int(getattr(model_manager.settings, "MAP_REDUCE_OVERLAP_CHARS", 250))
    max_windows = int(getattr(model_manager.settings, "MAP_REDUCE_MAX_WINDOWS", 16))
    summary_model = str(getattr(model_manager.settings, "SUMMARY_MODEL", "") or "").strip() or None

    should_map_reduce = (
        request.use_map_reduce
        if request.use_map_reduce is not None
        else len(full_text) > trigger_chars
    )

    used_map_reduce = False
    windows_summarized = 1
    lecture_title = full_title
    sources = all_sources

    if should_map_reduce:
        windows = _split_summary_windows(full_text, window_chars, overlap_chars, max_windows)
        if len(windows) > 1:
            semaphore = asyncio.Semaphore(4)
            partials = await asyncio.gather(
                *[
                    _map_window(window, request.target_language, semaphore, summary_model)
                    for window in windows
                ]
            )
            combined_content = "\n\n---\n\n".join(p for p in partials if p)[:max_chars].rstrip()
            if not combined_content:
                combined_content = full_text[:max_chars].rstrip()
            used_map_reduce = True
            windows_summarized = len(windows)
        else:
            combined_content, sources, lecture_title = assemble_context_and_sources(
                payloads,
                max_chars=max_chars,
                spread=request.topic is None,
            )
    else:
        combined_content, sources, lecture_title = assemble_context_and_sources(
            payloads,
            max_chars=max_chars,
            spread=request.topic is None,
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

    reduce_kwargs: dict[str, object] = {"json_schema": SummaryContent}
    if summary_model is not None:
        reduce_kwargs["model"] = summary_model
    raw_output = await llm.agenerate(messages, **reduce_kwargs)
    summary = parse_llm_json(raw_output, SummaryContent, label="summary")

    if request.save_course_summary:
        storage_text = _format_summary_for_storage(summary)
        if storage_text:
            try:
                summary_vector = await embeddings.aembed(storage_text)
                await store_course_summary(request.course_id, storage_text, summary_vector)
            except Exception:
                pass

    return SummaryResponse(
        summary=summary,
        sources=sources,
        used_map_reduce=used_map_reduce,
        windows_summarized=windows_summarized,
    )
