from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

DetailLevel = Literal["brief", "standard", "comprehensive"]


class SummaryRequest(BaseModel):
    course_id: str = Field(..., min_length=1)
    document_id: str | None = Field(default=None)
    topic: str | None = Field(default=None)
    detail_level: DetailLevel = Field(default="standard")
    target_language: str | None = Field(default=None)
    use_map_reduce: bool | None = Field(default=None)
    save_course_summary: bool = Field(default=False)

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


class KeyConcept(BaseModel):
    concept: str
    explanation: str


class DefinitionItem(BaseModel):
    term: str
    definition: str


class SummaryContent(BaseModel):
    title: str
    overview: str
    key_concepts: list[KeyConcept]
    definitions: list[DefinitionItem]
    takeaways: list[str]
    real_world_examples: list[str] = Field(min_length=2, max_length=4)
    self_check_questions: list[str] = Field(min_length=3, max_length=5)


class SummaryResponse(BaseModel):
    summary: SummaryContent
    sources: list[str] = Field(default_factory=list)
    used_map_reduce: bool = Field(default=False)
    windows_summarized: int = Field(default=1, ge=1)
