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

_DIFFICULTY_ORDER: tuple[QuizDifficulty, ...] = ("easy", "medium", "hard")
_MAX_MISTAKE_EXAMPLES = 8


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
    unassessed = sorted(t for t, score in scores.items() if score.total == score.skipped)
    ranked = sorted(
        (t for t in scores if t not in unassessed),
        key=lambda t: (scores[t].accuracy_percent, -scores[t].total, t),
    )
    strengths = sorted(
        (t for t in ranked if scores[t].accuracy_percent >= 80),
        key=lambda t: (-scores[t].accuracy_percent, -scores[t].total, t),
    )
    needs_review_topics = [t for t in ranked if 60 <= scores[t].accuracy_percent < 80]
    by_difficulty = {
        key: _score(difficulties[key])
        for key in _DIFFICULTY_ORDER
        if key in difficulties
    }
    return PerformanceMetrics(
        overall=overall,
        by_topic=scores,
        by_difficulty=by_difficulty,
        mastery_level=level,
        unassessed_topics=unassessed,
        strengths=strengths,
        needs_review_topics=needs_review_topics,
        weak_topics=[t for t in ranked if scores[t].accuracy_percent < 60],
        repeated_error_topics=[t for t in ranked if scores[t].incorrect >= 2],
    )


def _select_mistake_examples(
    results: list[QuestionResult],
    metrics: PerformanceMetrics,
    limit: int = _MAX_MISTAKE_EXAMPLES,
) -> list[dict[str, str]]:
    buckets: dict[str, list[dict[str, str]]] = defaultdict(list)
    for item in results:
        if item.student_answer is None or item.student_answer == item.correct_answer:
            continue
        example: dict[str, str] = {
            "topic": item.topic,
            "difficulty": item.difficulty,
            "question": item.question[:180],
            "selected": item.student_answer[:80],
            "expected": item.correct_answer[:80],
        }
        explanation = item.explanation.strip()
        if explanation:
            example["explanation"] = explanation[:160]
        buckets[item.topic].append(example)

    priority_topics = [
        *metrics.weak_topics,
        *metrics.needs_review_topics,
    ]
    seen = set(priority_topics)
    ordered_topics = [t for t in priority_topics if t in buckets] + sorted(
        t for t in buckets if t not in seen
    )

    selected: list[dict[str, str]] = []
    round_idx = 0
    while len(selected) < limit:
        added = False
        for topic in ordered_topics:
            items = buckets[topic]
            if round_idx < len(items):
                selected.append(items[round_idx])
                added = True
                if len(selected) >= limit:
                    break
        if not added:
            break
        round_idx += 1
    return selected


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

    mistakes = _select_mistake_examples(request.quiz_results, metrics)
    language = "Arabic" if request.target_language in ("ar", "Arabic") else "English"
    schema = PerformanceFeedback.model_json_schema()
    if metrics.overall.incorrect < 2:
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
            quiz_results={"incorrect_examples": mistakes},
            computed_metrics=metrics.model_dump(),
            target_language=language,
            json_schema=schema,
        )
        raw = await llm.agenerate(messages, json_schema=schema, think=False, temperature=0)
        feedback = parse_llm_json(raw, PerformanceFeedback, label="performance")
        if single_summary:
            if language == "Arabic":
                ar_outcome = "صحيحة" if metrics.overall.correct else "غير صحيحة"
                feedback.summary = (
                    f"الإجابة الوحيدة كانت {ar_outcome}. لا تكفي إجابة واحدة لتحديد مستوى الإتقان."
                )
            else:
                feedback.summary = single_summary
        if metrics.overall.incorrect < 2 and feedback.error_patterns:
            feedback.error_patterns = []
    except ModelConnectionError as exc:
        logger.warning("Performance feedback unavailable from Ollama: %s", exc)
        report.feedback_status = "unavailable"
    except PromptInputError as exc:
        logger.warning("Performance feedback skipped due to prompt input error: %s", exc)
        report.feedback_status = "unavailable"
    except ModelOutputError as exc:
        logger.warning("Performance feedback failed validation: %s", exc)
        report.feedback_status = "invalid_output"
    else:
        report.feedback = feedback
        report.feedback_status = "generated"
    return report
