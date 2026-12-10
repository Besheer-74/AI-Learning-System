from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

FlashcardDifficulty = Literal["easy", "medium", "hard"]


class FlashcardRequest(BaseModel):
    course_id: str = Field(..., min_length=1)
    document_id: str | None = Field(default=None)
    topic: str | None = Field(default=None)
    num_cards: int = Field(default=10, ge=1, le=30)
    difficulty: FlashcardDifficulty | None = Field(default=None)
    target_language: str | None = Field(default=None)

    @field_validator("course_id", mode="before")
    @classmethod
    def _strip_course_id(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip()
        return value

    @field_validator("document_id", "topic", "target_language", mode="before")
    @classmethod
    def _clean_optional_str(cls, value: object) -> object:
        if isinstance(value, str):
            stripped = value.strip()
            return stripped or None
        return value


class FlashcardItem(BaseModel):
    front: str
    back: str
    hint: str | None = Field(default=None)
    difficulty: FlashcardDifficulty = Field(default="medium")
    category: str | None = Field(default=None)
    source_reference: str | None = Field(default=None)
    tags: list[str] = Field(default_factory=list)

    @field_validator("difficulty", mode="before")
    @classmethod
    def _normalize_difficulty(cls, value: object) -> object:
        if value is None:
            return "medium"
        if isinstance(value, str):
            stripped = value.strip().lower()
            return stripped or "medium"
        return value


class FlashcardsContent(BaseModel):
    title: str
    cards: list[FlashcardItem] = Field(default_factory=list)


class FlashcardsResponse(BaseModel):
    flashcards: FlashcardsContent
    sources: list[str] = Field(default_factory=list)


class ExplainCardRequest(BaseModel):
    course_id: str = Field(..., min_length=1)
    document_id: str | None = Field(default=None)
    front: str = Field(..., min_length=1)
    back: str = Field(..., min_length=1)
    target_language: str | None = Field(default=None)

    @field_validator("course_id", "front", "back", mode="before")
    @classmethod
    def _strip_required_str(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip()
        return value

    @field_validator("document_id", "target_language", mode="before")
    @classmethod
    def _clean_optional_str(cls, value: object) -> object:
        if isinstance(value, str):
            stripped = value.strip()
            return stripped or None
        return value


class ExplainCardContent(BaseModel):
    explanation: str
    example: str | None = Field(default=None)


class ExplainCardResponse(BaseModel):
    explanation: str
    example: str | None = Field(default=None)
    sources: list[str] = Field(default_factory=list)
