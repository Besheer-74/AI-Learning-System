from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from app.schemas.quiz import QuizDifficulty, QuizQuestion

Label = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]
FeedbackText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=800)]


class QuestionResult(QuizQuestion):
    model_config = ConfigDict(extra="forbid")

    topic: Label
    student_answer: str | None = Field(description="Exact selected option, or null if skipped")

    @model_validator(mode="after")
    def validate_submission(self) -> "QuestionResult":
        if not self.question.strip() or any(not option.strip() for option in self.options):
            raise ValueError("Question and options must not be blank")
        if len({option.strip() for option in self.options}) != len(self.options):
            raise ValueError("Options must be distinct")
        if self.student_answer is not None and self.student_answer not in self.options:
            raise ValueError("student_answer must match an option or be null")
        return self


class PerformanceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    course_id: Label
    student_id: Label | None = None
    quiz_results: list[QuestionResult] = Field(min_length=1, max_length=20)
    target_language: Literal["Arabic", "English", "ar", "en"] = "Arabic"
    include_feedback: bool = True


class Score(BaseModel):
    total: int
    correct: int
    incorrect: int
    skipped: int
    accuracy_percent: float


class PerformanceMetrics(BaseModel):
    overall: Score
    by_topic: dict[str, Score]
    by_difficulty: dict[QuizDifficulty, Score]
    mastery_level: Literal["insufficient_data", "beginner", "developing", "proficient", "advanced"]
    unassessed_topics: list[str]
    strengths: list[str]
    weak_topics: list[str]
    repeated_error_topics: list[str]


class PerformanceFeedback(BaseModel):
    model_config = ConfigDict(extra="forbid")

    summary: FeedbackText
    error_patterns: list[FeedbackText] = Field(max_length=4)
    recommendations: list[FeedbackText] = Field(min_length=1, max_length=4)


class PerformanceResponse(BaseModel):
    course_id: str
    student_id: str | None
    metrics: PerformanceMetrics
    feedback_status: Literal["generated", "not_requested", "unavailable", "invalid_output"]
    feedback: PerformanceFeedback | None = None
