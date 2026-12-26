from datetime import date
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from app.schemas.quiz import QuizDifficulty, QuizQuestion

Label = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]
FeedbackText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=800)]


class QuestionResult(QuizQuestion):
    model_config = ConfigDict(extra="forbid")

    topic: Label
    student_answer: str | None = Field(description="Exact selected option, or null if skipped")
    explanation: str = ""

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
    needs_review_topics: list[str]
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


class LearningPlanRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    performance: PerformanceResponse = Field(description="Response from POST /analytics/performance")
    start_date: date = Field(default_factory=date.today)
    exam_date: date | None = Field(default=None, description="Study ends before this date")
    plan_duration_days: int | None = Field(
        default=None, ge=1, le=90, strict=True,
        description="Defaults to seven days when exam_date is omitted",
    )
    available_hours_per_week: float = Field(
        default=7, ge=0.5, le=80, strict=True,
        description="Divided evenly across seven days and rounded down to whole minutes per day",
    )
    focus_topics: list[Label] = Field(default_factory=list, max_length=20)
    target_language: Literal["Arabic", "English", "ar", "en"] | None = Field(
        default=None,
        description="Omit for an instant English plan. Set a language for optional Ollama coaching.",
    )

    @property
    def duration_days(self) -> int:
        if self.exam_date is not None:
            return (self.exam_date - self.start_date).days
        return self.plan_duration_days or 7

    @model_validator(mode="after")
    def validate_plan(self) -> "LearningPlanRequest":
        if self.exam_date is not None and self.plan_duration_days is not None:
            raise ValueError("Specify either exam_date or plan_duration_days")
        if not 1 <= self.duration_days <= 90:
            raise ValueError("The exam must be 1 to 90 days after the start date")
        if (date.max - self.start_date).days < self.duration_days - 1:
            raise ValueError("The plan exceeds the supported date range")
        metrics = self.performance.metrics
        topics = metrics.by_topic
        if not 1 <= len(topics) <= 20 or any(
            not name or name.strip() != name or len(name) > 120 for name in topics
        ):
            raise ValueError("A plan needs 1 to 20 named topics")
        groups = [
            *metrics.weak_topics, *metrics.needs_review_topics,
            *metrics.unassessed_topics, *metrics.strengths,
        ]
        if len(groups) != len(topics) or set(groups) != set(topics):
            raise ValueError("Every topic must appear in exactly one performance group")
        for topic, score in topics.items():
            if (
                not 1 <= score.total <= 20
                or min(score.correct, score.incorrect, score.skipped) < 0
                or score.correct + score.incorrect + score.skipped != score.total
                or score.accuracy_percent != round(100 * score.correct / score.total, 2)
            ):
                raise ValueError("Invalid topic score in performance report")
            if score.skipped == score.total:
                expected = metrics.unassessed_topics
            elif score.accuracy_percent < 60:
                expected = metrics.weak_topics
            elif score.accuracy_percent < 80:
                expected = metrics.needs_review_topics
            else:
                expected = metrics.strengths
            if topic not in expected:
                raise ValueError("Topic group does not match the score")
        if not 1 <= metrics.overall.total <= 20 or any(
            sum(getattr(score, key) for score in topics.values()) != getattr(metrics.overall, key)
            for key in ("total", "correct", "incorrect", "skipped")
        ):
            raise ValueError("Topic scores must add up to the overall result")
        if not set(self.focus_topics).issubset(topics):
            raise ValueError("Focus topics must come from this performance report")
        if len(set(self.focus_topics)) != len(self.focus_topics):
            raise ValueError("Focus topics must be distinct")
        return self


StudyAction = Literal["diagnostic", "correction", "review", "practice", "recall", "retest"]


class StudyGuide(BaseModel):
    model_config = ConfigDict(extra="forbid")

    activities: list[FeedbackText] = Field(min_length=1, max_length=3)
    success_criteria: FeedbackText


class PlanCoaching(BaseModel):
    model_config = ConfigDict(extra="forbid")

    plan_title: Label
    guides: dict[StudyAction, StudyGuide] = Field(min_length=1, max_length=6)


class StudySession(StudyGuide):
    day_number: int = Field(ge=1, le=90)
    study_date: date
    topic: Label
    action: StudyAction
    estimated_minutes: int = Field(ge=4, le=45)


class LearningPlanResponse(BaseModel):
    course_id: str
    student_id: str | None
    plan_title: str
    duration_days: int
    daily_minutes_budget: int
    total_minutes: int
    priority_topics: list[str]
    unscheduled_topics: list[str]
    milestones: list[StudySession]
    content_language: Literal["en", "ar"]
    coaching_status: Literal["not_requested", "generated", "unavailable", "invalid_output"]
