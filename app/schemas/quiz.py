from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

QuizDifficulty = Literal["easy", "medium", "hard"]
QuestionType = Literal["mcq", "true_false", "mixed"]


class QuizRequest(BaseModel):
    course_id: str = Field(..., min_length=1)
    document_id: str | None = Field(default=None)
    topic: str | None = Field(default=None)
    num_questions: int = Field(default=5, ge=1, le=20)
    difficulty: QuizDifficulty = Field(default="medium")
    question_type: QuestionType = Field(default="mcq")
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


class QuizQuestion(BaseModel):
    question: str
    question_type: Literal["multiple_choice", "true_false"]
    options: list[str] = Field(min_length=2)
    correct_answer: str
    explanation: str
    difficulty: QuizDifficulty

    @model_validator(mode="after")
    def _validate_answer(self) -> "QuizQuestion":
        if self.correct_answer not in self.options:
            raise ValueError("correct_answer must exactly match one of the options")
        if self.question_type == "true_false" and len(self.options) != 2:
            raise ValueError("true_false questions must have exactly two options")
        if self.question_type == "multiple_choice" and len(self.options) != 4:
            raise ValueError("multiple_choice questions must have exactly four options")
        return self


class QuizContent(BaseModel):
    title: str
    questions: list[QuizQuestion] = Field(min_length=1)


class QuizResponse(BaseModel):
    quiz: QuizContent
    sources: list[str] = Field(default_factory=list)
