from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

TutorMode = Literal["direct", "socratic", "exam_prep"]


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1)

    @field_validator("content", mode="before")
    @classmethod
    def _strip_content(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip()
        return value


class TutorRequest(BaseModel):
    course_id: str = Field(..., min_length=1)
    question: str = Field(..., min_length=1)
    document_id: str | None = Field(default=None)
    chat_history: list[ChatMessage] = Field(default_factory=list, max_length=20)
    mode: TutorMode = Field(default="direct")
    target_language: str | None = Field(default=None)
    include_summary: bool = Field(default=True)
    use_reranker: bool | None = Field(default=None)

    @field_validator("course_id", "question", mode="before")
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


class TutorContent(BaseModel):
    answer: str
    key_points: list[str] = Field(default_factory=list)
    follow_up_questions: list[str] = Field(default_factory=list)
    grounded_in_material: bool = Field(default=True)


class TutorResponse(BaseModel):
    reply: TutorContent
    sources: list[str] = Field(default_factory=list)
    used_summary: bool = Field(default=False)
    reranked: bool = Field(default=False)
