import asyncio
import logging
from collections import Counter
from datetime import timedelta
from decimal import Decimal
from math import ceil

logger = logging.getLogger(__name__)

from app.core.exceptions import ModelConnectionError, ModelOutputError, PromptInputError
from app.core.prompt_manager import prompt_manager
from app.models.llm import llm
from app.schemas.analytics import (
    LearningPlanRequest,
    LearningPlanResponse,
    PerformanceMetrics,
    PlanCoaching,
    StudyAction,
    StudyGuide,
    StudySession,
)
from app.workflows.common import parse_llm_json

_GUIDES: dict[StudyAction, StudyGuide] = {
    "diagnostic": StudyGuide(
        activities=["Try a skipped question without notes.", "Check it against the answer key."],
        success_criteria="Record the result and identify one step you need to check.",
    ),
    "correction": StudyGuide(
        activities=["Find the first mistake in a missed question.", "Redo it from scratch."],
        success_criteria="Explain the correction and solve the question without hints.",
    ),
    "review": StudyGuide(
        activities=["Review one worked example.", "Close your notes and reconstruct the steps."],
        success_criteria="Explain why each step follows without looking at the solution.",
    ),
    "practice": StudyGuide(
        activities=["Solve a new problem on this topic.", "Compare your reasoning with a solution."],
        success_criteria="Complete a new example independently and justify the answer.",
    ),
    "recall": StudyGuide(
        activities=["Write the key idea from memory.", "Check it and make a card for any gap."],
        success_criteria="Recall the idea accurately and give an example without notes.",
    ),
    "retest": StudyGuide(
        activities=["Retry a previous question without hints.", "Check your answer and reasoning."],
        success_criteria="Answer independently and flag any remaining uncertainty.",
    ),
}


def _topic_weights(metrics: PerformanceMetrics, focus: list[str]) -> dict[str, int]:
    weights = {
        **dict.fromkeys(metrics.weak_topics, 4),
        **dict.fromkeys(metrics.needs_review_topics, 3),
        **dict.fromkeys(metrics.unassessed_topics, 2),
        **dict.fromkeys(metrics.strengths, 1),
    }
    for topic in weights:
        if metrics.by_topic[topic].incorrect >= 2:
            weights[topic] += 1
        if topic in focus:
            weights[topic] += 2
    return weights


def _action(metrics: PerformanceMetrics, topic: str, visits: int, final_review: bool) -> StudyAction:
    if visits == 0:
        if topic in metrics.unassessed_topics:
            return "diagnostic"
        if metrics.by_topic[topic].incorrect:
            return "correction"
        if topic in metrics.strengths:
            return "recall"
        return "review"
    if final_review:
        return "retest"
    return ("practice", "recall", "retest")[(visits - 1) % 3]


def build_schedule(request: LearningPlanRequest) -> LearningPlanResponse:
    report = request.performance
    metrics = report.metrics
    weights = _topic_weights(metrics, request.focus_topics)
    priority = sorted(weights, key=lambda t: (-weights[t], metrics.by_topic[t].accuracy_percent))
    budget = int(Decimal(str(request.available_hours_per_week)) * 60 // 7)
    days = request.duration_days
    coverage_slots = min(budget // 15, ceil(len(priority) / days))
    slots = max(ceil(budget / 40), coverage_slots)
    spread_across_days = slots * max(weights.values()) <= sum(weights.values())
    base, remainder = divmod(budget, slots)
    spent: Counter[str] = Counter()
    visits: Counter[str] = Counter()
    sessions: list[StudySession] = []

    for day in range(1, days + 1):
        study_date = request.start_date + timedelta(days=day - 1)
        today: list[str] = []
        for slot in range(slots):
            if day == days and len(spent) == len(priority) and priority[0] not in today:
                topic = priority[0]
            else:
                candidates = (
                    [t for t in priority if t not in today] if spread_across_days else priority
                )
                topic = min(candidates, key=lambda t: spent[t] / weights[t])
            today.append(topic)
            spent[topic] += base + int(slot < remainder)

        for slot, topic in enumerate(today):
            final_review = day == days and topic not in today[slot + 1:]
            action = _action(metrics, topic, visits[topic], final_review)
            minutes = base + int(slot < remainder)
            guide = _GUIDES[action]
            sessions.append(StudySession(
                day_number=day,
                study_date=study_date,
                topic=topic,
                action=action,
                estimated_minutes=minutes,
                activities=guide.activities,
                success_criteria=guide.success_criteria,
            ))
            visits[topic] += 1

    return LearningPlanResponse(
        course_id=report.course_id,
        student_id=report.student_id,
        plan_title="Personal study plan",
        duration_days=days,
        daily_minutes_budget=budget,
        total_minutes=sum(spent.values()),
        priority_topics=priority,
        unscheduled_topics=[topic for topic in priority if topic not in visits],
        milestones=sessions,
        content_language="en",
        coaching_status="not_requested",
    )


async def generate_learning_plan(request: LearningPlanRequest) -> LearningPlanResponse:
    plan = build_schedule(request)
    if request.target_language is None:
        return plan

    language = "Arabic" if request.target_language in ("Arabic", "ar") else "English"
    actions = sorted({session.action for session in plan.milestones})
    schema = PlanCoaching.model_json_schema()
    schema["properties"]["guides"] = {
        "type": "object",
        "required": actions,
        "properties": {key: {"$ref": "#/$defs/StudyGuide"} for key in actions},
        "additionalProperties": False,
    }
    try:
        messages = prompt_manager.build_learning_plan_messages(
            student_progress={
                "guides": {key: _GUIDES[key].model_dump() for key in actions},
            },
            target_language=language,
            plan_duration_days=plan.duration_days,
            available_hours_per_week=request.available_hours_per_week,
            json_schema=schema,
            coaching_only=True,
        )
        raw = await asyncio.wait_for(
            llm.agenerate(messages, json_schema=schema, temperature=0, think=False, num_predict=900),
            timeout=90,
        )
        coaching = parse_llm_json(raw, PlanCoaching, label="learning plan coaching")
        if set(coaching.guides) != set(actions):
            raise ModelOutputError("Coaching guides do not match the scheduled activities")
    except (ModelConnectionError, PromptInputError, asyncio.TimeoutError) as exc:
        logger.warning("Learning plan coaching unavailable: %s", exc)
        plan.coaching_status = "unavailable"
    except ModelOutputError as exc:
        logger.warning("Learning plan coaching failed validation: %s", exc)
        plan.coaching_status = "invalid_output"
    else:
        plan.plan_title = coaching.plan_title
        plan.content_language = "ar" if language == "Arabic" else "en"
        plan.coaching_status = "generated"
        for session in plan.milestones:
            guide = coaching.guides[session.action]
            session.activities = guide.activities
            session.success_criteria = guide.success_criteria
    return plan
