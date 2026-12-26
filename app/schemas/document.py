from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

from app.schemas.summary import SummaryContent

Label = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]


def _clean_optional_str(value: object) -> object:
    if isinstance(value, str):
        stripped = value.strip()
        return stripped or None
    return value


class DocumentIngestionResponse(BaseModel):
    course_id: str
    document_id: str
    filename: str
    chunks_created: int = Field(ge=1)


class YouTubeIngestionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    course_id: Label
    url: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]
    document_id: Label | None = None
    languages: list[str] = Field(
        default_factory=lambda: ["ar", "en", "en-US", "en-GB"],
        min_length=1,
        max_length=10,
    )
    prefer_captions: bool = True
    summarize: bool = False
    target_language: str | None = None

    @field_validator("document_id", "target_language", mode="before")
    @classmethod
    def _normalize_optional(cls, value: object) -> object:
        return _clean_optional_str(value)


class YouTubeIngestionResponse(BaseModel):
    course_id: str
    document_id: str
    url: str
    video_id: str
    transcript_source: Literal["captions", "whisper"]
    transcript_chars: int = Field(ge=1)
    chunks_created: int = Field(ge=1)
    summary: SummaryContent | None = None


class DocumentDeleteResponse(BaseModel):
    course_id: str
    document_id: str | None = None
    deleted: bool
