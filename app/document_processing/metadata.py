from __future__ import annotations

from typing import Any

from app.workflows.common import chunk_sort_key, extract_source_reference


def build_document_metadata(
    *,
    course_id: str,
    document_id: str,
    filename: str,
    text: str,
    chunk_index: int,
    ingestion_version: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "course_id": course_id,
        "document_id": document_id,
        "filename": filename,
        "text": text,
        "chunk_index": chunk_index,
        "ingestion_version": ingestion_version,
    }
    if extra:
        payload.update(extra)
    return payload


__all__ = [
    "build_document_metadata",
    "chunk_sort_key",
    "extract_source_reference",
]
