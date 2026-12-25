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
