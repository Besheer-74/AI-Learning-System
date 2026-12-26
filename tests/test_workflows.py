from collections import Counter
from datetime import date, timedelta

import pytest

from app.core.exceptions import ModelConnectionError


def _result(answer, topic="Python", difficulty="easy"):
    return {
        "topic": topic, "question": "Is Python a programming language?",
        "question_type": "true_false", "options": ["Yes", "No"],
        "correct_answer": "Yes", "student_answer": answer,
        "difficulty": difficulty, "explanation": "Python is a programming language.",
    }


def _submit(client, results, **options):
    return client.post("/analytics/performance", json={
        "course_id": "cs101", "quiz_results": results, **options,
    })


@pytest.mark.parametrize("correct,level", [
    (0, "beginner"), (9, "beginner"), (10, "developing"), (14, "developing"),
    (15, "proficient"), (17, "proficient"), (18, "advanced"), (20, "advanced"),
])
def test_attempt_levels(client, mock_llm, correct, level):
    results = [_result("Yes" if i < correct else "No") for i in range(20)]
    response = _submit(client, results, include_feedback=False)
    assert response.status_code == 200
    metrics = response.json()["metrics"]
    assert metrics["mastery_level"] == level
    assert metrics["overall"]["accuracy_percent"] == 5 * correct
    assert not mock_llm.calls


def test_breakdowns_and_skips(client):
    results = [
        _result("Yes"), _result("No", "Loops"), _result("No", "Loops", "hard"),
        _result(None, "Lists"), _result("Yes", "Types"), _result(None, "Types"),
    ]
    metrics = _submit(client, results, include_feedback=False).json()["metrics"]
    assert metrics["overall"] == {
        "total": 6, "correct": 2, "incorrect": 2, "skipped": 2, "accuracy_percent": 33.33,
    }
    assert metrics["by_difficulty"]["hard"]["incorrect"] == 1
    assert metrics["by_topic"]["Types"]["accuracy_percent"] == 50
    assert metrics["weak_topics"] == ["Loops", "Types"]
    assert metrics["repeated_error_topics"] == ["Loops"]
    assert metrics["strengths"] == ["Python"]
    assert metrics["unassessed_topics"] == ["Lists"]


def test_no_answers(client):
    metrics = _submit(client, [_result(None)], include_feedback=False).json()["metrics"]
    assert metrics["mastery_level"] == "insufficient_data"
    assert metrics["weak_topics"] == metrics["strengths"] == []


@pytest.mark.parametrize("results", [
    [], [_result("Maybe")], [_result("Yes")] * 21, [_result(None, " ")],
    [dict(_result("Yes"), options=["Yes", "Yes"])],
])
def test_invalid_attempt(client, mock_llm, results):
    assert _submit(client, results).status_code == 422
    assert not mock_llm.calls


@pytest.mark.parametrize("language,name", [("ar", "Arabic"), ("en", "English")])
def test_quiz_to_feedback(client, mock_llm, valid_quiz_payload, language, name):
    mock_llm.set_json(valid_quiz_payload)
    quiz = client.post("/quizzes", json={"course_id": "cs101", "num_questions": 2})
    results = quiz.json()["quiz"]["questions"]
    for item in results:
        item.update(topic="Optimization", student_answer=item["correct_answer"])
    feedback = {"summary": "Good recall", "error_patterns": [], "recommendations": ["Practice"]}
    mock_llm.set_json(feedback)
    report = _submit(client, results, student_id="private-id", target_language=language).json()
    assert report["feedback"] == feedback
    assert report["metrics"]["overall"]["accuracy_percent"] == 100
    assert report["feedback_status"] == "generated"
    messages = str(mock_llm.calls[-1]["messages"])
    assert name in messages and "private-id" not in messages


def test_single_error_keeps_advice_without_claiming_a_pattern(client, mock_llm):
    mock_llm.set_json({
        "summary": "Review Python.",
        "error_patterns": ["Repeated confusion"],
        "recommendations": ["Review the example."],
    })
    report = _submit(client, [_result("No")], target_language="en").json()
    assert report["feedback_status"] == "generated"
    assert report["feedback"]["error_patterns"] == []
    assert "incorrect" in report["feedback"]["summary"]
    assert report["feedback"]["recommendations"] == ["Review the example."]


@pytest.mark.parametrize("status", ["unavailable", "invalid_output"])
def test_feedback_failure_preserves_metrics(client, mock_llm, status):
    if status == "unavailable":
        mock_llm.set_error(ModelConnectionError())
    else:
        mock_llm.set_raw("broken JSON")
    report = _submit(client, [_result("Yes")]).json()
    assert report["feedback_status"] == status
    assert report["feedback"] is None
    assert report["metrics"]["overall"]["correct"] == 1


def test_ml_example_topic_buckets_and_ordering(client):
    results = (
        [_result("Yes", "Linear Regression", "hard") for _ in range(5)]
        + [_result("Yes", "Classification", "easy") for _ in range(4)]
        + [_result("No", "Classification", "medium")]
        + [_result("Yes", "Gradient Descent", "easy") for _ in range(3)]
        + [_result("No", "Gradient Descent", "medium") for _ in range(2)]
        + [_result("Yes", "Neural Networks", "easy") for _ in range(2)]
        + [_result("No", "Neural Networks", "hard") for _ in range(3)]
    )
    response = _submit(client, results, include_feedback=False)
    assert response.status_code == 200
    metrics = response.json()["metrics"]
    assert metrics["overall"] == {
        "total": 20, "correct": 14, "incorrect": 6, "skipped": 0, "accuracy_percent": 70.0,
    }
    assert metrics["strengths"] == ["Linear Regression", "Classification"]
    assert metrics["needs_review_topics"] == ["Gradient Descent"]
    assert metrics["weak_topics"] == ["Neural Networks"]
    assert list(metrics["by_difficulty"].keys()) == ["easy", "medium", "hard"]


def test_optional_explanation_and_context_forwarding(client, mock_llm):
    no_explanation = _result("Yes", topic="Regression")
    del no_explanation["explanation"]
    with_explanation = _result("No", topic="Neural Networks")
    with_explanation["explanation"] = "Backpropagation propagates loss gradients backward."

    mock_llm.set_json({
        "summary": "Review Neural Networks.",
        "error_patterns": [],
        "recommendations": ["Practice backpropagation step by step."],
    })
    response = _submit(client, [no_explanation, with_explanation])
    assert response.status_code == 200
    assert response.json()["feedback_status"] == "generated"
    user_prompt = mock_llm.calls[-1]["messages"][1]["content"]
    assert "Backpropagation propagates loss gradients backward." in user_prompt


def test_mistake_sampling_covers_multiple_weak_topics(client, mock_llm):
    results = (
        [_result("No", topic="TopicA") for _ in range(6)]
        + [_result("No", topic="TopicB") for _ in range(3)]
    )
    mock_llm.set_json({
        "summary": "Both topics need practice.",
        "error_patterns": ["Repeated mistakes across topics."],
        "recommendations": ["Review TopicA and TopicB."],
    })
    response = _submit(client, results)
    assert response.status_code == 200
    user_prompt = mock_llm.calls[-1]["messages"][1]["content"]
    assert user_prompt.count('"topic": "TopicA"') == 5
    assert user_prompt.count('"topic": "TopicB"') == 3
    assert '"incorrect_examples": [' in user_prompt
    assert user_prompt.count('"selected": "No"') == 8


def _plan(client, results, **options):
    response = _submit(client, results, student_id="private-id", include_feedback=False)
    assert response.status_code == 200
    return client.post("/analytics/learning-plan", json={
        "performance": response.json(), "start_date": "2028-02-26", **options,
    })


def test_plan_from_performance_to_exam(client, mock_llm, mock_embeddings):
    results = [
        _result("Yes", "Types"), _result("No", "Loops"), _result("No", "Loops"),
        _result(None, "Lists"), _result("Yes", "Classes"), _result("Yes", "Classes"),
        _result("No", "Classes"),
    ]
    response = _plan(client, results, exam_date="2028-03-04")
    assert response.status_code == 200
    plan = response.json()
    assert plan["course_id"] == "cs101" and plan["student_id"] == "private-id"
    assert plan["priority_topics"] == ["Loops", "Classes", "Lists", "Types"]
    assert plan["unscheduled_topics"] == []
    assert plan["duration_days"] == 7
    assert plan["milestones"][0]["action"] == "correction"
    assert plan["milestones"][-1]["study_date"] == "2028-03-03"
    minutes = Counter()
    for session in plan["milestones"]:
        assert session["activities"] and session["success_criteria"]
        minutes[session["topic"]] += session["estimated_minutes"]
    assert minutes["Loops"] > minutes["Classes"] > minutes["Types"]
    assert any(
        s["day_number"] == 7 and s["topic"] == "Loops" and s["action"] == "retest"
        for s in plan["milestones"]
    )
    assert len({(s["day_number"], s["topic"]) for s in plan["milestones"]}) == 14
    assert plan["coaching_status"] == "not_requested"
    assert not mock_llm.calls and not mock_embeddings.aembed_calls


@pytest.mark.parametrize("hours,days", [(0.5, 1), (1.5, 3), (7, 7), (10.25, 12), (80, 90)])
def test_plan_time_limits(client, hours, days):
    results = [_result("No", f"Topic {i}") for i in range(20)]
    result = _plan(client, results, available_hours_per_week=hours, plan_duration_days=days)
    assert result.status_code == 200
    plan = result.json()
    per_day = Counter()
    covered = set()
    for session in plan["milestones"]:
        day = session["day_number"]
        assert session["study_date"] == (date(2028, 2, 26) + timedelta(days=day - 1)).isoformat()
        assert 0 < session["estimated_minutes"] <= 45
        per_day[day] += session["estimated_minutes"]
        covered.add(session["topic"])
    assert set(per_day) == set(range(1, days + 1))
    assert max(per_day.values()) <= plan["daily_minutes_budget"] <= hours * 60 / 7
    assert plan["total_minutes"] == sum(per_day.values())
    assert covered == set(plan["priority_topics"]) - set(plan["unscheduled_topics"])
    if days == 1:
        assert len(plan["unscheduled_topics"]) == 19


def test_skipped_topics_start_with_diagnostic(client):
    plan = _plan(client, [_result(None)], plan_duration_days=2).json()
    assert plan["milestones"][0]["action"] == "diagnostic"
    assert plan["milestones"][-1]["action"] == "retest"
    assert all(s["action"] != "correction" for s in plan["milestones"])


def test_focus_changes_order_for_equal_scores(client):
    results = [_result("Yes", "Data"), _result("Yes", "Functions")]
    plan = _plan(client, results, focus_topics=["Functions"]).json()
    assert plan["milestones"][0]["topic"] == "Functions"
    assert plan["milestones"][0]["action"] == "recall"


@pytest.mark.parametrize("options", [
    {"exam_date": "2028-02-26"}, {"exam_date": "2028-02-25"},
    {"exam_date": "2028-03-01", "plan_duration_days": 2},
    {"available_hours_per_week": 0}, {"available_hours_per_week": 81},
    {"plan_duration_days": 91}, {"plan_duration_days": 0},
    {"focus_topics": ["Unknown"]}, {"focus_topics": ["Python", "Python"]},
])
def test_invalid_plan_options(client, mock_llm, options):
    assert _plan(client, [_result("Yes")], **options).status_code == 422
    assert not mock_llm.calls


def test_plan_rejects_inconsistent_topic_scores(client):
    report = _submit(client, [_result("No")], include_feedback=False).json()
    report["metrics"]["by_topic"]["Python"]["correct"] = 1
    response = client.post("/analytics/learning-plan", json={"performance": report})
    assert response.status_code == 422


def test_plan_rejects_misclassified_topics(client):
    report = _submit(client, [_result(None)], include_feedback=False).json()
    report["metrics"].update(weak_topics=["Python"], unassessed_topics=[])
    response = client.post("/analytics/learning-plan", json={"performance": report})
    assert response.status_code == 422


def test_short_plan_preserves_first_pass_before_retesting(client):
    results = [_result("No", "Loops"), _result(None, "Sets"), _result("Yes", "Types")]
    plan = _plan(client, results, plan_duration_days=3, available_hours_per_week=3.5).json()
    assert [s["topic"] for s in plan["milestones"]] == ["Loops", "Sets", "Types"]
    assert not plan["unscheduled_topics"]


def test_coaching_keeps_schedule_and_excludes_student_data(client, mock_llm):
    results = [_result("No", "Python")]
    baseline = _plan(client, results, plan_duration_days=30).json()
    actions = {item["action"] for item in baseline["milestones"]}
    guide = {"activities": ["Redo the example."], "success_criteria": "Check every step."}
    mock_llm.set_json({"plan_title": "Review plan", "guides": dict.fromkeys(actions, guide)})
    plan = _plan(client, results, plan_duration_days=30, target_language="en").json()
    assert plan["coaching_status"] == "generated"
    assert len(mock_llm.calls) == 1
    messages = str(mock_llm.calls[0]["messages"])
    assert "private-id" not in messages and "cs101" not in messages
    for item, before in zip(plan["milestones"], baseline["milestones"], strict=True):
        assert item == {**before, **guide}


@pytest.mark.parametrize("failure", ["unavailable", "invalid_output", "incomplete"])
def test_coaching_failure_keeps_local_plan(client, mock_llm, failure):
    if failure == "unavailable":
        mock_llm.set_error(ModelConnectionError())
    elif failure == "incomplete":
        mock_llm.set_json({
            "plan_title": "Incomplete",
            "guides": {"practice": {"activities": ["Practice"], "success_criteria": "Check"}},
        })
    else:
        mock_llm.set_raw("not JSON")
    results = [_result("No")]
    baseline = _plan(client, results).json()
    plan = _plan(client, results, target_language="ar").json()
    assert "Arabic" in str(mock_llm.calls[0]["messages"])
    status = "unavailable" if failure == "unavailable" else "invalid_output"
    assert plan == {**baseline, "coaching_status": status}
