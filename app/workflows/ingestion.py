from __future__ import annotations

import asyncio
import hashlib
import os
import re
import subprocess
import tempfile
from http import HTTPStatus
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse
from uuid import NAMESPACE_URL, uuid4, uuid5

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
from app.schemas.document import (
    DocumentDeleteResponse,
    DocumentIngestionResponse,
    YouTubeIngestionRequest,
    YouTubeIngestionResponse,
)
from app.schemas.summary import SummaryContent, SummaryRequest
from app.workflows.common import validate_collection_dimension
from app.workflows.summary import generate_summary

_ALLOWED_EXTENSIONS = {".pdf", ".docx", ".pptx", ".txt", ".md", ".html"}
_MAX_FILE_BYTES = 20 * 1024 * 1024
_MAX_DOCUMENT_CHUNKS = 1000
_YOUTUBE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{6,20}$")
_YOUTUBE_PATH_RE = re.compile(r"/(?:shorts|embed|live|v)/([A-Za-z0-9_-]{6,20})")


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


def ingest_text_chunks(
    *,
    course_id: str,
    document_id: str,
    filename: str,
    text: str,
    extra_payload: dict[str, Any] | None = None,
) -> DocumentIngestionResponse:
    chunk_size = int(model_manager.settings.CHUNK_SIZE)
    overlap = int(model_manager.settings.CHUNK_OVERLAP)
    if chunk_size < 2 or overlap < 0 or overlap >= chunk_size // 2:
        raise AIServiceError(
            "CHUNK_SIZE must be at least 2 and CHUNK_OVERLAP must be less than half of it"
        )
    chunks = _split_text(text, chunk_size, overlap)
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
    version_source = f"{chunk_size}:{overlap}\n{text}"
    ingestion_version = hashlib.sha256(version_source.encode("utf-8")).hexdigest()
    try:
        with model_manager.local_qdrant_guard():
            if not client.collection_exists(collection_name):
                client.create_collection(
                    collection_name=collection_name,
                    vectors_config=VectorParams(size=len(vectors[0]), distance=Distance.COSINE),
                )
            else:
                validate_collection_dimension(client, collection_name, len(vectors[0]))

            points = []
            for index, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True)):
                payload: dict[str, Any] = {
                    "course_id": course_id,
                    "document_id": document_id,
                    "filename": filename,
                    "text": chunk,
                    "chunk_index": index,
                    "ingestion_version": ingestion_version,
                }
                if extra_payload:
                    payload.update(extra_payload)
                points.append(
                    PointStruct(
                        id=str(
                            uuid5(
                                NAMESPACE_URL,
                                f"{course_id}/{document_id}/{ingestion_version}/{index}",
                            )
                        ),
                        vector=vector,
                        payload=payload,
                    )
                )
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


def ingest_document(
    *, course_id: str, document_id: str, filename: str, contents: bytes
) -> DocumentIngestionResponse:
    markdown = _extract_markdown(contents, filename)
    return ingest_text_chunks(
        course_id=course_id,
        document_id=document_id,
        filename=filename,
        text=markdown,
    )


def extract_youtube_video_id(url: str) -> str:
    parsed = urlparse(url.strip())
    host = parsed.netloc.lower()
    if host.startswith("www."):
        host = host[4:]

    video_id: str | None = None
    if host == "youtu.be":
        video_id = parsed.path.strip("/").split("/")[0]
    elif host in {"youtube.com", "m.youtube.com", "music.youtube.com"}:
        if parsed.path == "/watch":
            values = parse_qs(parsed.query).get("v")
            if values:
                video_id = values[0]
        else:
            match = _YOUTUBE_PATH_RE.search(parsed.path)
            if match:
                video_id = match.group(1)

    if not video_id or not _YOUTUBE_ID_RE.match(video_id):
        raise DocumentProcessingError(f"Invalid YouTube URL: {url}")
    return video_id


def _fetch_youtube_captions(video_id: str, languages: list[str]) -> str:
    from youtube_transcript_api import YouTubeTranscriptApi

    if hasattr(YouTubeTranscriptApi, "get_transcript"):
        segments = YouTubeTranscriptApi.get_transcript(video_id, languages=languages)
    else:
        segments = YouTubeTranscriptApi().fetch(video_id, languages=languages)

    lines: list[str] = []
    for segment in segments:
        if isinstance(segment, dict):
            text = str(segment.get("text") or "").strip()
        else:
            text = str(getattr(segment, "text", "") or "").strip()
        if text:
            lines.append(text)
    transcript = "\n".join(lines).strip()
    if not transcript:
        raise RuntimeError("Empty captions transcript returned")
    return transcript


def _transcribe_youtube_audio(url: str) -> str:
    from faster_whisper import WhisperModel

    preferred_format = str(
        getattr(
            model_manager.settings,
            "YTDLP_FORMAT",
            "ba[ext=m4a]/bestaudio[ext=m4a]/140/bestaudio/best",
        )
    )
    cookies_path = str(getattr(model_manager.settings, "YTDLP_COOKIES", "") or "").strip()
    retries = str(int(getattr(model_manager.settings, "YTDLP_RETRIES", 3)))
    model_size = str(getattr(model_manager.settings, "WHISPER_MODEL", "small"))

    format_candidates = [
        preferred_format,
        "140/251/250/249",
        "bestaudio[acodec!=none]",
        "bestaudio",
        "worstaudio",
    ]
    with tempfile.TemporaryDirectory() as tmp_dir:
        audio_base = os.path.join(tmp_dir, "audio")
        produced_mp3 = f"{audio_base}.mp3"
        success_path: str | None = None
        last_err = ""
        for fmt in format_candidates:
            command = [
                "yt-dlp",
                url,
                "-f",
                fmt,
                "--no-playlist",
                "--ignore-errors",
                "--no-cache-dir",
                "--extract-audio",
                "--audio-format",
                "mp3",
                "--retries",
                retries,
                "--fragment-retries",
                retries,
                "-o",
                f"{audio_base}.%(ext)s",
            ]
            if cookies_path and os.path.exists(cookies_path):
                command.extend(["--cookies", cookies_path])
            proc = subprocess.run(command, capture_output=True, text=True, check=False)
            if proc.returncode == 0 and os.path.exists(produced_mp3):
                success_path = produced_mp3
                break
            last_err = f"Format '{fmt}' failed (rc={proc.returncode}): {proc.stderr[:300]}"

        if not success_path:
            raise RuntimeError(f"yt-dlp failed for all formats. Last error: {last_err}")

        whisper = WhisperModel(model_size, device="cpu", compute_type="int8")
        segments, _ = whisper.transcribe(success_path, beam_size=1)
        lines = [seg.text.strip() for seg in segments if getattr(seg, "text", "").strip()]
        transcript = "\n".join(lines).strip()
        if not transcript:
            raise RuntimeError("Whisper produced an empty transcript")
        return transcript


async def _obtain_youtube_transcript(
    url: str,
    video_id: str,
    languages: list[str],
    prefer_captions: bool,
) -> tuple[str, str]:
    steps = (
        ("captions", "whisper") if prefer_captions else ("whisper", "captions")
    )
    errors: list[str] = []
    for source in steps:
        try:
            if source == "captions":
                text = await asyncio.to_thread(_fetch_youtube_captions, video_id, languages)
            else:
                text = await asyncio.to_thread(_transcribe_youtube_audio, url)
            if text and text.strip():
                return text, source
        except Exception as exc:
            errors.append(f"{source}: {exc}")
    raise DocumentProcessingError(
        f"Failed to extract transcript for YouTube video '{video_id}' ({'; '.join(errors)})"
    )


async def ingest_youtube(request: YouTubeIngestionRequest) -> YouTubeIngestionResponse:
    video_id = extract_youtube_video_id(request.url)
    transcript, transcript_source = await _obtain_youtube_transcript(
        url=request.url,
        video_id=video_id,
        languages=request.languages,
        prefer_captions=request.prefer_captions,
    )
    document_id = request.document_id or f"yt-{video_id}-{uuid4().hex[:8]}"
    ingested = await asyncio.to_thread(
        ingest_text_chunks,
        course_id=request.course_id,
        document_id=document_id,
        filename=f"youtube:{video_id}",
        text=transcript,
        extra_payload={
            "source": request.url,
            "type": f"youtube_{transcript_source}",
            "video_id": video_id,
        },
    )

    summary_content: SummaryContent | None = None
    if request.summarize:
        try:
            summary_response = await generate_summary(
                SummaryRequest(
                    course_id=request.course_id,
                    document_id=document_id,
                    target_language=request.target_language,
                    save_course_summary=True,
                )
            )
            summary_content = summary_response.summary
        except Exception:
            summary_content = None

    return YouTubeIngestionResponse(
        course_id=request.course_id,
        document_id=document_id,
        url=request.url,
        video_id=video_id,
        transcript_source="captions" if transcript_source == "captions" else "whisper",
        transcript_chars=len(transcript),
        chunks_created=ingested.chunks_created,
        summary=summary_content,
    )


def _delete_document_sync(course_id: str, document_id: str | None) -> bool:
    try:
        client = model_manager.get_qdrant_client()
        collection_name = model_manager.settings.COURSE_COLLECTION_NAME
        with model_manager.local_qdrant_guard():
            if not client.collection_exists(collection_name):
                return False

            conditions = [
                FieldCondition(key="course_id", match=MatchValue(value=course_id)),
            ]
            if document_id is not None:
                conditions.append(
                    FieldCondition(key="document_id", match=MatchValue(value=document_id))
                )
            client.delete(
                collection_name=collection_name,
                points_selector=Filter(must=conditions),
                wait=True,
            )
        return True
    except AIServiceError:
        raise
    except Exception as exc:
        raise VectorStoreError(f"Failed to delete document vectors from Qdrant: {exc}") from exc


async def delete_document(
    *,
    course_id: str,
    document_id: str | None = None,
) -> DocumentDeleteResponse:
    clean_course_id = course_id.strip()
    clean_document_id = document_id.strip() if document_id is not None else None
    if not clean_course_id:
        raise AIServiceError(
            "course_id must not be blank",
            status_code=HTTPStatus.UNPROCESSABLE_ENTITY,
        )
    if document_id is not None and not clean_document_id:
        raise AIServiceError(
            "document_id must not be blank",
            status_code=HTTPStatus.UNPROCESSABLE_ENTITY,
        )
    deleted = await asyncio.to_thread(
        _delete_document_sync, clean_course_id, clean_document_id
    )
    return DocumentDeleteResponse(
        course_id=clean_course_id,
        document_id=clean_document_id,
        deleted=deleted,
    )
