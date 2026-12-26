from __future__ import annotations

from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    computed_field,
    field_validator,
    model_validator,
)

Label = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]
QuestionText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


def _clean_optional_str(value: object) -> object:
    if isinstance(value, str):
        stripped = value.strip()
        return stripped or None
    return value


class CommunityQuestionIndexRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    course_id: Label
    question_id: Label
    question: QuestionText
    body: str | None = Field(default=None, max_length=4000)
    topic: Label | None = None

    @field_validator("body", "topic", mode="before")
    @classmethod
    def _normalize_optional(cls, value: object) -> object:
        return _clean_optional_str(value)


class CommunityQuestionIndexResponse(BaseModel):
    course_id: str
    question_id: str
    indexed: bool = True


class CommunityQuestionDeleteResponse(BaseModel):
    course_id: str
    question_id: str
    deleted: bool


class DuplicateQuestionsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    course_id: Label
    question: QuestionText
    body: str | None = Field(default=None, max_length=4000)
    topic: Label | None = None
    exclude_question_id: Label | None = None
    top_k: int = Field(default=5, ge=1, le=20)
    similarity_threshold: float | None = Field(default=None, ge=0.0, le=1.0)

    @field_validator("body", "topic", "exclude_question_id", mode="before")
    @classmethod
    def _normalize_optional(cls, value: object) -> object:
        return _clean_optional_str(value)


class SimilarQuestion(BaseModel):
    question_id: str
    course_id: str
    question: str
    body: str | None = None
    topic: str | None = None
    similarity_score: float = Field(ge=0.0, le=1.0)
    similarity_percent: float = Field(ge=0.0, le=100.0)
    is_duplicate: bool


class DuplicateQuestionsResponse(BaseModel):
    course_id: str
    is_duplicate: bool
    threshold_used: float = Field(ge=0.0, le=1.0)
    total_matches: int = Field(ge=0)
    similar_questions: list[SimilarQuestion] = Field(default_factory=list)


SubmissionType = Literal["question", "answer", "comment", "post"]
ModerationAction = Literal["approve", "flag_for_review", "reject"]
ModerationCategory = Literal[
    "toxicity_or_harassment",
    "spam_or_scam",
    "academic_dishonesty",
    "pii_or_safety",
    "off_topic_or_low_quality",
]
Severity = Literal["none", "low", "medium", "high"]
ModerationFailure = Literal[
    "context_limit", "model_unavailable", "timeout", "invalid_output", "busy",
]


class ModerationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    submission_text: str = Field(min_length=1, max_length=8000)
    submission_type: SubmissionType = "question"
    course_topic: str | None = Field(default=None, max_length=200)
    community_guidelines: str | None = Field(default=None, max_length=1000)
    target_language: Literal["ar", "en", "Arabic", "English"] | None = None

    @field_validator("submission_text", "course_topic", "community_guidelines")
    @classmethod
    def validate_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if "\x00" in value or not any(c.isprintable() and not c.isspace() for c in value):
            raise ValueError("Provide visible text without null characters")
        return value


class ModerationVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)

    action: ModerationAction
    categories: list[ModerationCategory] = Field(max_length=5)
    severity: Severity
    confidence: float = Field(ge=0, le=1, allow_inf_nan=False)
    reason: str = Field(min_length=1, max_length=300)

    @model_validator(mode="after")
    def validate_decision(self) -> "ModerationVerdict":
        if len(set(self.categories)) != len(self.categories):
            raise ValueError("Repeated moderation categories")
        if self.action == "approve" and (self.categories or self.severity != "none"):
            raise ValueError("Approval conflicts with reported concerns")
        if self.action == "reject" and (not self.categories or self.severity == "none"):
            raise ValueError("Rejection requires a specific violation")
        return self


class ModerationResponse(BaseModel):
    action: ModerationAction
    categories: list[ModerationCategory]
    severity: Severity | None
    confidence: float | None
    reason: str
    decision_source: Literal["model", "rule", "fallback"]
    review_reason: ModerationFailure | Literal[
        "sensitive_data", "repeated_links", "uncertain", "policy",
    ] | None = None

    @computed_field
    @property
    def requires_human_review(self) -> bool:
        return self.action == "flag_for_review"
