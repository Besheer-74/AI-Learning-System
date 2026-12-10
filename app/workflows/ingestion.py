from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, uuid5

from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

from app.core.exceptions import AIServiceError, DocumentProcessingError, VectorStoreError
from app.core.model_manager import model_manager
from app.models.embeddings import embeddings
from app.schemas.document import DocumentIngestionResponse

_ALLOWED_EXTENSIONS = {".pdf", ".docx", ".pptx", ".txt", ".md", ".html"}
_MAX_FILE_BYTES = 20 * 1024 * 1024
_MAX_DOCUMENT_CHUNKS = 1000


def _split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    normalized = "\n".join(line.strip() for line in text.splitlines() if line.strip())
    if not normalized:
        return []

    chunks: list[str] = []
    start = 0
    while start < len(normalized):
        end = min(start + chunk_size, len(normalized))
        if end < len(normalized):
            boundary = normalized.rfind(" ", start + chunk_size // 2, end)
            if boundary > start:
                end = boundary
        chunk = normalized[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(normalized):
            break
        start = max(end - overlap, start + 1)
    return chunks


def _extract_markdown(contents: bytes, filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix not in _ALLOWED_EXTENSIONS:
        raise DocumentProcessingError(
            f"Unsupported file type '{suffix}'. Supported types: PDF, DOCX, PPTX, TXT, MD, and HTML."
        )
    if not contents:
        raise DocumentProcessingError("The uploaded document is empty")
    if len(contents) > _MAX_FILE_BYTES:
        raise DocumentProcessingError("The uploaded document exceeds the 20 MB limit")

    try:
        if suffix in {".txt", ".md"}:
            markdown = contents.decode("utf-8-sig")
        else:
            temp_path: str | None = None
            try:
                with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temporary_file:
                    temporary_file.write(contents)
                    temp_path = temporary_file.name
                result = model_manager.get_docling_converter().convert(temp_path)
                markdown = result.document.export_to_markdown()
            finally:
                if temp_path is not None:
                    Path(temp_path).unlink(missing_ok=True)
    except AIServiceError:
        raise
    except Exception as exc:
        raise DocumentProcessingError(f"Failed to extract text from document: {exc}") from exc

    if not markdown or not markdown.strip():
        raise DocumentProcessingError("No readable text was found in the uploaded document")
    return markdown


def ingest_document(
    *, course_id: str, document_id: str, filename: str, contents: bytes
) -> DocumentIngestionResponse:
    markdown = _extract_markdown(contents, filename)
    chunk_size = int(model_manager.settings.CHUNK_SIZE)
    overlap = int(model_manager.settings.CHUNK_OVERLAP)
    if chunk_size < 2 or overlap < 0 or overlap >= chunk_size // 2:
        raise AIServiceError(
            "CHUNK_SIZE must be at least 2 and CHUNK_OVERLAP must be less than half of it"
        )
    chunks = _split_text(markdown, chunk_size, overlap)
    if not chunks:
        raise DocumentProcessingError("No readable text chunks were produced")
    if len(chunks) > _MAX_DOCUMENT_CHUNKS:
        raise DocumentProcessingError(
            f"The document is too large after extraction (over {_MAX_DOCUMENT_CHUNKS} chunks). "
            "Split it into smaller files and upload them separately."
        )

    vectors = embeddings.embed_many(chunks)
    if len(vectors) != len(chunks) or not vectors or not vectors[0]:
        raise AIServiceError("The embedding service returned invalid vectors")

    client = model_manager.get_qdrant_client()
    collection_name = model_manager.settings.COURSE_COLLECTION_NAME
    version_source = f"{chunk_size}:{overlap}\n{markdown}"
    ingestion_version = hashlib.sha256(version_source.encode("utf-8")).hexdigest()
    try:
        if not client.collection_exists(collection_name):
            client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(size=len(vectors[0]), distance=Distance.COSINE),
            )

        points = [
            PointStruct(
                id=str(
                    uuid5(
                        NAMESPACE_URL,
                        f"{course_id}/{document_id}/{ingestion_version}/{index}",
                    )
                ),
                vector=vector,
                payload={
                    "course_id": course_id,
                    "document_id": document_id,
                    "filename": filename,
                    "text": chunk,
                    "chunk_index": index,
                    "ingestion_version": ingestion_version,
                },
            )
            for index, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True))
        ]
        client.upsert(collection_name=collection_name, points=points, wait=True)
        client.delete(
            collection_name=collection_name,
            points_selector=Filter(
                must=[
                    FieldCondition(key="course_id", match=MatchValue(value=course_id)),
                    FieldCondition(key="document_id", match=MatchValue(value=document_id)),
                ],
                must_not=[
                    FieldCondition(
                        key="ingestion_version",
                        match=MatchValue(value=ingestion_version),
                    )
                ],
            ),
            wait=True,
        )
    except AIServiceError:
        raise
    except Exception as exc:
        raise VectorStoreError(f"Failed to store document chunks in Qdrant: {exc}") from exc

    return DocumentIngestionResponse(
        course_id=course_id,
        document_id=document_id,
        filename=filename,
        chunks_created=len(chunks),
    )
