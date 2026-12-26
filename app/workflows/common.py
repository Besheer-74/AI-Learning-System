from __future__ import annotations

import asyncio
import re
from typing import Any, TypeVar
from uuid import NAMESPACE_URL, uuid5

from pydantic import BaseModel, ValidationError
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

from app.core.exceptions import AIServiceError, ModelOutputError, VectorStoreError
from app.core.model_manager import model_manager

DEFAULT_MAX_CONTEXT_CHARS = 12_000
_SCROLL_BATCH_SIZE = 25
_MAX_SCROLL_CHUNKS = 1000
_MAX_SPREAD_CANDIDATES = 24
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)

TModel = TypeVar("TModel", bound=BaseModel)


def build_qdrant_filter(
    course_id: str,
    document_id: str | None,
    *,
    exclude_course_summary: bool = True,
) -> Filter:
    conditions = [
        FieldCondition(key="course_id", match=MatchValue(value=course_id)),
    ]
    if document_id is not None:
        conditions.append(
            FieldCondition(key="document_id", match=MatchValue(value=document_id))
        )
    must_not: list[FieldCondition] | None = None
    if exclude_course_summary:
        must_not = [
            FieldCondition(key="type", match=MatchValue(value="course_summary"))
        ]
    return Filter(must=conditions, must_not=must_not)


def extract_chunk_text(payload: dict[str, Any]) -> str:
    raw = (
        payload.get("text")
        or payload.get("content")
        or payload.get("page_content")
        or ""
    )
    return str(raw).strip()


def extract_source_reference(payload: dict[str, Any]) -> str | None:
    base = (
        payload.get("source")
        or payload.get("filename")
        or payload.get("file_name")
        or payload.get("document_name")
        or payload.get("title")
        or payload.get("document_id")
    )
    if base is None:
        return None
    base_str = str(base).strip()
    if not base_str:
        return None

    location_parts: list[str] = []
    section = payload.get("section") or payload.get("heading")
    if section is not None and str(section).strip():
        location_parts.append(f"Section: {str(section).strip()}")

    page = payload.get("page_number")
    if page is None:
        page = payload.get("page")
    if page is not None and str(page).strip():
        location_parts.append(f"p. {str(page).strip()}")

    if location_parts:
        return f"{base_str} ({', '.join(location_parts)})"
    return base_str


def _to_int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def chunk_sort_key(payload: dict[str, Any]) -> tuple[str, int, int]:
    doc_id = str(payload.get("document_id") or "")
    page = payload.get("page_number")
    if page is None:
        page = payload.get("page")
    chunk_idx = payload.get("chunk_index")
    return (doc_id, _to_int(page), _to_int(chunk_idx))


def validate_collection_dimension(
    qdrant_client: Any,
    collection_name: str,
    vector_size: int,
) -> None:
    get_collection = getattr(qdrant_client, "get_collection", None)
    if not callable(get_collection):
        return
    try:
        info = get_collection(collection_name)
    except Exception:
        return
    config = getattr(info, "config", None)
    params = getattr(config, "params", None)
    vectors_cfg = getattr(params, "vectors", None)
    existing_size = getattr(vectors_cfg, "size", None)
    if isinstance(existing_size, int) and existing_size > 0 and existing_size != vector_size:
        raise VectorStoreError(
            f"Embedding dimension mismatch for collection '{collection_name}': "
            f"expected {existing_size}, got {vector_size}"
        )


def retrieve_chunks_scored_sync(
    course_id: str,
    document_id: str | None,
    query_vector: list[float] | None,
    *,
    top_k_min: int = 8,
) -> list[tuple[dict[str, Any], float | None]]:
    try:
        qdrant_client = model_manager.get_qdrant_client()
        collection_name = model_manager.settings.COURSE_COLLECTION_NAME
        with model_manager.local_qdrant_guard():
            if not qdrant_client.collection_exists(collection_name):
                return []

            qdrant_filter = build_qdrant_filter(course_id, document_id)

            if query_vector is not None:
                validate_collection_dimension(qdrant_client, collection_name, len(query_vector))
                limit = max(int(model_manager.settings.TOP_K_CHUNKS), top_k_min)
                response = qdrant_client.query_points(
                    collection_name=collection_name,
                    query=query_vector,
                    query_filter=qdrant_filter,
                    limit=limit,
                    with_payload=True,
                    with_vectors=False,
                )
                scored_points: list[tuple[dict[str, Any], float | None]] = []
                for point in response.points:
                    if isinstance(point.payload, dict):
                        raw_score = getattr(point, "score", None)
                        score_value = float(raw_score) if raw_score is not None else None
                        scored_points.append((point.payload, score_value))
                return scored_points

            payloads: list[dict[str, Any]] = []
            offset: Any = None
            while len(payloads) < _MAX_SCROLL_CHUNKS:
                batch_limit = min(_SCROLL_BATCH_SIZE, _MAX_SCROLL_CHUNKS - len(payloads))
                records, next_offset = qdrant_client.scroll(
                    collection_name=collection_name,
                    scroll_filter=qdrant_filter,
                    limit=batch_limit,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
                for record in records:
                    if isinstance(record.payload, dict):
                        payloads.append(record.payload)
                if next_offset is None or not records:
                    break
                offset = next_offset

            payloads.sort(key=chunk_sort_key)
            return [(payload, None) for payload in payloads]
    except AIServiceError:
        raise
    except Exception as exc:
        raise VectorStoreError(f"Failed to retrieve chunks from Qdrant: {exc}") from exc


async def retrieve_chunks_scored(
    course_id: str,
    document_id: str | None,
    query_vector: list[float] | None,
    *,
    top_k_min: int = 8,
) -> list[tuple[dict[str, Any], float | None]]:
    return await asyncio.to_thread(
        retrieve_chunks_scored_sync,
        course_id,
        document_id,
        query_vector,
        top_k_min=top_k_min,
    )


def retrieve_chunks_sync(
    course_id: str,
    document_id: str | None,
    query_vector: list[float] | None,
    *,
    top_k_min: int = 8,
) -> list[dict[str, Any]]:
    return [
        payload
        for payload, _ in retrieve_chunks_scored_sync(
            course_id,
            document_id,
            query_vector,
            top_k_min=top_k_min,
        )
    ]


async def retrieve_chunks(
    course_id: str,
    document_id: str | None,
    query_vector: list[float] | None,
    *,
    top_k_min: int = 8,
) -> list[dict[str, Any]]:
    return await asyncio.to_thread(
        retrieve_chunks_sync,
        course_id,
        document_id,
        query_vector,
        top_k_min=top_k_min,
    )


def fetch_course_summary_sync(course_id: str) -> str | None:
    try:
        qdrant_client = model_manager.get_qdrant_client()
        collection_name = model_manager.settings.COURSE_COLLECTION_NAME
        with model_manager.local_qdrant_guard():
            if not qdrant_client.collection_exists(collection_name):
                return None
            summary_filter = Filter(
                must=[
                    FieldCondition(key="course_id", match=MatchValue(value=course_id)),
                    FieldCondition(key="type", match=MatchValue(value="course_summary")),
                ]
            )
            records, _ = qdrant_client.scroll(
                collection_name=collection_name,
                scroll_filter=summary_filter,
                limit=1,
                with_payload=True,
                with_vectors=False,
            )
        for record in records:
            if isinstance(record.payload, dict):
                text = extract_chunk_text(record.payload)
                if text:
                    return text
        return None
    except Exception:
        return None


async def fetch_course_summary(course_id: str) -> str | None:
    return await asyncio.to_thread(fetch_course_summary_sync, course_id)


def store_course_summary_sync(
    course_id: str,
    summary_text: str,
    vector: list[float],
) -> None:
    clean_text = summary_text.strip()
    if not clean_text or not vector:
        return
    qdrant_client = model_manager.get_qdrant_client()
    collection_name = model_manager.settings.COURSE_COLLECTION_NAME
    point_id = str(uuid5(NAMESPACE_URL, f"course_summary/{course_id}"))
    with model_manager.local_qdrant_guard():
        if not qdrant_client.collection_exists(collection_name):
            qdrant_client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(size=len(vector), distance=Distance.COSINE),
            )
        else:
            validate_collection_dimension(qdrant_client, collection_name, len(vector))
        qdrant_client.upsert(
            collection_name=collection_name,
            points=[
                PointStruct(
                    id=point_id,
                    vector=vector,
                    payload={
                        "course_id": course_id,
                        "document_id": "__course_summary__",
                        "type": "course_summary",
                        "text": clean_text,
                    },
                )
            ],
            wait=True,
        )


async def store_course_summary(
    course_id: str,
    summary_text: str,
    vector: list[float],
) -> None:
    await asyncio.to_thread(store_course_summary_sync, course_id, summary_text, vector)


def assemble_context_and_sources(
    payloads: list[dict[str, Any]],
    *,
    max_chars: int,
    spread: bool = False,
    include_source_header: bool = False,
    numbered_sources: bool = False,
) -> tuple[str, list[str], str | None]:
    if spread and len(payloads) > _MAX_SPREAD_CANDIDATES:
        last_index = len(payloads) - 1
        payloads = [
            payloads[round(index * last_index / (_MAX_SPREAD_CANDIDATES - 1))]
            for index in range(_MAX_SPREAD_CANDIDATES)
        ]

    chunks: list[str] = []
    sources_map: dict[str, None] = {}
    lecture_title: str | None = None
    total_chars = 0
    separator = "\n\n---\n\n"
    source_idx = 1

    for payload in payloads:
        text = extract_chunk_text(payload)
        if not text:
            continue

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
        if numbered_sources:
            header = (
                f"[Source {source_idx} - {source_ref}]"
                if source_ref
                else f"[Source {source_idx}]"
            )
            formatted = f"{header}\n{text}"
        elif include_source_header and source_ref:
            formatted = f"[Source: {source_ref}]\n{text}"
        else:
            formatted = text

        added_len = len(formatted) + (len(separator) if chunks else 0)
        if chunks and total_chars + added_len > max_chars:
            if not spread:
                break
            remaining = max_chars - total_chars - len(separator)
            if remaining <= 0:
                break
            formatted = formatted[:remaining].rstrip()
            if not formatted:
                break
            added_len = len(formatted) + len(separator)

        if not chunks and len(formatted) > max_chars:
            formatted = formatted[:max_chars].rstrip()
            added_len = len(formatted)

        chunks.append(formatted)
        total_chars += added_len
        source_idx += 1

        if source_ref is not None:
            sources_map[source_ref] = None
        if total_chars >= max_chars:
            break

    return separator.join(chunks), list(sources_map.keys()), lecture_title


def format_missing_chunks_message(
    course_id: str,
    document_id: str | None = None,
    topic: str | None = None,
) -> str:
    filters_desc = f"course_id='{course_id}'"
    if document_id is not None:
        filters_desc += f", document_id='{document_id}'"
    if topic is not None:
        filters_desc += f", topic='{topic}'"
    return f"No matching course material chunks found for {filters_desc}"


def parse_llm_json(
    raw_output: str,
    model_cls: type[TModel],
    *,
    label: str,
) -> TModel:
    cleaned = _THINK_BLOCK_RE.sub("", raw_output).strip()
    if not cleaned:
        raise ModelOutputError(f"Model returned an empty {label} response")

    cleaned = _CODE_FENCE_RE.sub("", cleaned).strip()
    if not (cleaned.startswith("{") and cleaned.endswith("}")):
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]

    try:
        return model_cls.model_validate_json(cleaned)
    except (ValidationError, ValueError) as exc:
        raise ModelOutputError(f"Invalid {label} JSON output from model: {exc}") from exc
