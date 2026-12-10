from __future__ import annotations

import asyncio
import logging
from uuid import uuid4

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status

from app.core.exceptions import AIServiceError
from app.schemas.document import DocumentIngestionResponse
from app.workflows.ingestion import ingest_document

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/documents", tags=["Documents"])
_MAX_FILE_BYTES = 20 * 1024 * 1024


@router.post(
    "", response_model=DocumentIngestionResponse, status_code=status.HTTP_201_CREATED
)
async def upload_document(
    course_id: str = Form(..., min_length=1),
    document_id: str | None = Form(default=None),
    file: UploadFile = File(...),
) -> DocumentIngestionResponse:
    normalized_course_id = course_id.strip()
    if not normalized_course_id:
        raise HTTPException(status_code=422, detail="course_id must not be blank")

    filename = file.filename or ""
    if not filename:
        raise HTTPException(status_code=422, detail="An uploaded filename is required")

    contents = await file.read(_MAX_FILE_BYTES + 1)
    await file.close()
    if len(contents) > _MAX_FILE_BYTES:
        raise HTTPException(status_code=413, detail="The uploaded document exceeds the 20 MB limit")

    try:
        return await asyncio.to_thread(
            ingest_document,
            course_id=normalized_course_id,
            document_id=(document_id or "").strip() or str(uuid4()),
            filename=filename,
            contents=contents,
        )
    except AIServiceError as exc:
        if int(exc.status_code) >= 500:
            logger.exception("Document ingestion failed")
        else:
            logger.warning("Document ingestion rejected: %s", exc.message)
        raise HTTPException(
            status_code=int(exc.status_code),
            detail=exc.message,
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected error while ingesting document")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while processing the document.",
        ) from exc
