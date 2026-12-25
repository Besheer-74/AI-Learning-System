import logging
from collections import defaultdict

from app.core.exceptions import ModelConnectionError, ModelOutputError, PromptInputError
from app.core.prompt_manager import prompt_manager
from app.models.llm import llm
from app.schemas.analytics import (
    PerformanceFeedback,
    PerformanceMetrics,
    PerformanceRequest,
    PerformanceResponse,
    QuestionResult,
    Score,
)
from app.schemas.quiz import QuizDifficulty
from app.workflows.common import parse_llm_json

logger = logging.getLogger(__name__)


def _score(items: list[QuestionResult]) -> Score:
    correct = sum(item.student_answer == item.correct_answer for item in items)
    skipped = sum(item.student_answer is None for item in items)
    return Score(
        total=len(items),
        correct=correct,
        incorrect=len(items) - correct - skipped,
        skipped=skipped,
        accuracy_percent=round(100 * correct / len(items), 2),
    )


def compute_metrics(results: list[QuestionResult]) -> PerformanceMetrics:
    topics: dict[str, list[QuestionResult]] = defaultdict(list)
    difficulties: dict[QuizDifficulty, list[QuestionResult]] = defaultdict(list)
    for item in results:
        topics[item.topic].append(item)
        difficulties[item.difficulty].append(item)

    overall = _score(results)
    accuracy = overall.accuracy_percent
    if overall.skipped == overall.total:
        level = "insufficient_data"
    elif accuracy >= 90:
        level = "advanced"
    elif accuracy >= 75:
        level = "proficient"
    elif accuracy >= 50:
        level = "developing"
    else:
        level = "beginner"

    scores = {topic: _score(items) for topic, items in topics.items()}
    unassessed = [t for t, score in scores.items() if score.total == score.skipped]
    ranked = sorted(
        (t for t in scores if t not in unassessed),
        key=lambda t: (scores[t].accuracy_percent, -scores[t].total, t),
    )
    return PerformanceMetrics(
        overall=overall,
        by_topic=scores,
        by_difficulty={key: _score(items) for key, items in difficulties.items()},
        mastery_level=level,
        unassessed_topics=unassessed,
        strengths=[t for t in ranked if scores[t].accuracy_percent >= 80],
        weak_topics=[t for t in ranked if scores[t].accuracy_percent < 60],
        repeated_error_topics=[t for t in ranked if scores[t].incorrect >= 2],
    )


async def analyze_performance(request: PerformanceRequest) -> PerformanceResponse:
    metrics = compute_metrics(request.quiz_results)
    report = PerformanceResponse(
        course_id=request.course_id,
        student_id=request.student_id,
        metrics=metrics,
        feedback_status="not_requested",
    )
    if not request.include_feedback:
        return report

    mistakes = [
        {
            "topic": item.topic,
            "difficulty": item.difficulty,
            "question": item.question[:180],
            "selected": item.student_answer[:80],
            "expected": item.correct_answer[:80],
        }
        for item in request.quiz_results
        if item.student_answer is not None and item.student_answer != item.correct_answer
    ]
    language = "Arabic" if request.target_language in ("ar", "Arabic") else "English"
    priority = {topic: i for i, topic in enumerate(metrics.weak_topics)}
    mistakes.sort(key=lambda item: priority.get(item["topic"], len(priority)))
    schema = PerformanceFeedback.model_json_schema()
    if len(mistakes) < 2:
        schema["properties"]["error_patterns"]["maxItems"] = 0
    single_summary = None
    if metrics.overall.total - metrics.overall.skipped == 1:
        outcome = "correct" if metrics.overall.correct else "incorrect"
        single_summary = (
            f"The only attempted answer was {outcome}. One answer cannot establish mastery."
        )
        schema["properties"]["summary"]["description"] = (
            f"Translate this statement into {language} without adding conclusions: {single_summary}"
        )
    try:
        messages = prompt_manager.build_performance_messages(
            quiz_results={"incorrect_examples": mistakes[:5]},
            computed_metrics=metrics.model_dump(),
            target_language=language,
            json_schema=schema,
        )
        raw = await llm.agenerate(messages, json_schema=schema, think=False, temperature=0)
        feedback = parse_llm_json(raw, PerformanceFeedback, label="performance")
        if single_summary and language == "English":
            feedback.summary = single_summary
        if metrics.overall.incorrect < 2 and feedback.error_patterns:
            feedback.error_patterns = []
    except (ModelConnectionError, PromptInputError):
        logger.warning("Performance feedback unavailable from Ollama")
        report.feedback_status = "unavailable"
    except ModelOutputError:
        logger.warning("Performance feedback failed validation")
        report.feedback_status = "invalid_output"
    else:
        report.feedback = feedback
        report.feedback_status = "generated"
    return report
