from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

FlashcardDifficulty = Literal["easy", "medium", "hard"]


class FlashcardRequest(BaseModel):
    course_id: str = Field(..., min_length=1)
    document_id: str | None = Field(default=None)
    topic: str | None = Field(default=None)
    num_cards: int = Field(default=10, ge=1, le=30)
    difficulty: FlashcardDifficulty | None = Field(default=None)
    target_language: str | None = Field(default=None)
    existing_fronts: list[str] = Field(default_factory=list, max_length=200)
    deduplicate: bool = Field(default=True)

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
    duplicates_removed: int = Field(default=0, ge=0)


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


class FlashcardReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    card_id: str = Field(..., min_length=1, max_length=120)
    current_box: int = Field(default=1, ge=1, le=5)
    correct: bool
    reviewed_at: datetime | None = None

    @field_validator("card_id", mode="before")
    @classmethod
    def _strip_card_id(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip()
        return value


class FlashcardReviewResponse(BaseModel):
    card_id: str
    previous_box: int
    next_box: int
    interval_days: int
    next_due_at: datetime
    mastered: bool


class LeitnerCardState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    card_id: str = Field(..., min_length=1, max_length=120)
    front: str = Field(..., min_length=1)
    back: str = Field(..., min_length=1)
    box: int = Field(default=1, ge=1, le=5)
    next_due_at: datetime

    @field_validator("card_id", "front", "back", mode="before")
    @classmethod
    def _strip_fields(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip()
        return value


class NextDueFlashcardRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cards: list[LeitnerCardState] = Field(min_length=1, max_length=500)
    exclude_card_id: str | None = Field(default=None, max_length=120)
    now: datetime | None = None

    @field_validator("exclude_card_id", mode="before")
    @classmethod
    def _clean_exclude(cls, value: object) -> object:
        if isinstance(value, str):
            stripped = value.strip()
            return stripped or None
        return value


class NextDueFlashcardResponse(BaseModel):
    card: LeitnerCardState | None = None
    is_due: bool = False
    due_count: int = Field(default=0, ge=0)
    box_counts: dict[int, int] = Field(default_factory=dict)
