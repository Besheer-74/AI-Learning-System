from __future__ import annotations

import asyncio
import json
import time
from typing import Any

from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from app.core.model_manager import model_manager
from app.evaluation.metrics import (
    citation_grounding_rate,
    json_validity_rate,
    latency_summary,
)
from app.main import app


def _missing_models(ollama_health: dict[str, Any]) -> list[str]:
    models = ollama_health.get("models") or {}
    return [name for name, installed in models.items() if not installed]


async def run_live_smoke(course_id: str = "live_smoke_course") -> dict[str, Any]:
    health = await model_manager.async_health_status()
    ollama_health = health.get("ollama", {})
    missing = _missing_models(ollama_health)
    if not ollama_health.get("connected") or missing:
        instructions = []
        if not ollama_health.get("connected"):
            instructions.append("Start Ollama at " + model_manager.settings.OLLAMA_BASE_URL)
        for model_name in missing:
            instructions.append(f"ollama pull {model_name}")
        return {
            "ready": False,
            "health": health,
            "instructions": instructions,
            "steps": [],
        }

    memory_qdrant = QdrantClient(":memory:")
    original_getter = model_manager.get_qdrant_client
    model_manager.get_qdrant_client = lambda: memory_qdrant

    steps: list[dict[str, Any]] = []
    latencies: list[float] = []
    outcomes: list[bool] = []
    tutor_citation_rate: float | None = None

    def _record(step_name: str, status_code: int, elapsed_ms: float, ok: bool, detail: Any = None) -> None:
        latencies.append(elapsed_ms)
        outcomes.append(ok)
        entry: dict[str, Any] = {
            "step": step_name,
            "status_code": status_code,
            "latency_ms": round(elapsed_ms, 2),
            "ok": ok,
        }
        if detail is not None:
            entry["detail"] = detail
        steps.append(entry)

    try:
        with TestClient(app) as client:
            lecture = (
                "Gradient descent updates model parameters opposite to the loss gradient. "
                "The learning rate controls the magnitude of each step during training. "
                "Overfitting happens when a model memorizes training data instead of generalizing."
            )
            t0 = time.perf_counter()
            res = client.post(
                "/documents",
                data={"course_id": course_id, "document_id": "smoke-doc"},
                files={"file": ("smoke.txt", lecture.encode("utf-8"), "text/plain")},
            )
            _record("documents", res.status_code, (time.perf_counter() - t0) * 1000.0, res.status_code == 201)

            t0 = time.perf_counter()
            res = client.post(
                "/summaries",
                json={
                    "course_id": course_id,
                    "target_language": "Arabic",
                    "save_course_summary": True,
                },
            )
            _record("summaries", res.status_code, (time.perf_counter() - t0) * 1000.0, res.status_code == 200)

            t0 = time.perf_counter()
            res = client.post(
                "/tutor",
                json={
                    "course_id": course_id,
                    "question": "ما دور معدل التعلم في النزول التدريجي؟",
                    "target_language": "Arabic",
                    "include_summary": True,
                },
            )
            ok = res.status_code == 200
            if ok:
                body = res.json()
                tutor_citation_rate = citation_grounding_rate(
                    body["reply"]["answer"], len(body.get("sources", []))
                )
            _record("tutor", res.status_code, (time.perf_counter() - t0) * 1000.0, ok, {"citation_rate": tutor_citation_rate})

            t0 = time.perf_counter()
            perf_res = client.post(
                "/analytics/performance",
                json={
                    "course_id": course_id,
                    "target_language": "ar",
                    "quiz_results": [
                        {
                            "topic": "Optimization",
                            "question": "What does the learning rate control?",
                            "question_type": "multiple_choice",
                            "options": ["Step size", "Batch count", "Layers", "Classes"],
                            "correct_answer": "Step size",
                            "student_answer": "Batch count",
                            "difficulty": "easy",
                        },
                        {
                            "topic": "Optimization",
                            "question": "Which direction does gradient descent move?",
                            "question_type": "true_false",
                            "options": ["Opposite gradient", "Along gradient"],
                            "correct_answer": "Opposite gradient",
                            "student_answer": "Along gradient",
                            "difficulty": "medium",
                        },
                        {
                            "topic": "Generalization",
                            "question": "Overfitting means memorizing training data.",
                            "question_type": "true_false",
                            "options": ["True", "False"],
                            "correct_answer": "True",
                            "student_answer": "True",
                            "difficulty": "easy",
                        },
                    ],
                },
            )
            perf_ok = perf_res.status_code == 200 and perf_res.json().get("feedback_status") == "generated"
            _record("performance", perf_res.status_code, (time.perf_counter() - t0) * 1000.0, perf_ok)

            if perf_res.status_code == 200:
                t0 = time.perf_counter()
                plan_res = client.post(
                    "/analytics/learning-plan",
                    json={
                        "performance": perf_res.json(),
                        "plan_duration_days": 5,
                        "target_language": "ar",
                    },
                )
                plan_ok = plan_res.status_code == 200 and plan_res.json().get("coaching_status") == "generated"
                _record("learning_plan", plan_res.status_code, (time.perf_counter() - t0) * 1000.0, plan_ok)

            t0 = time.perf_counter()
            mod_res = client.post(
                "/community/moderate",
                json={"submission_text": "هل يمكن شرح الفرق بين overfitting و underfitting؟"},
            )
            _record("moderation", mod_res.status_code, (time.perf_counter() - t0) * 1000.0, mod_res.status_code == 200)

            t0 = time.perf_counter()
            idx_res = client.post(
                "/community/questions",
                json={
                    "course_id": course_id,
                    "question_id": "smoke-q1",
                    "question": "Explain the weight update rule in GD",
                },
            )
            dup_res = client.post(
                "/community/duplicate-questions",
                json={
                    "course_id": course_id,
                    "question": "How does gradient descent update weights?",
                },
            )
            body = dup_res.json() if dup_res.status_code == 200 else {}
            matches = body.get("similar_questions", [])
            unrelated = client.post(
                "/community/duplicate-questions",
                json={"course_id": course_id, "question": "How do I invert a matrix?"},
            )
            dup_ok = (
                idx_res.status_code == 201
                and body.get("is_duplicate") is True
                and len(matches) == 1
                and matches[0]["question_id"] == "smoke-q1"
                and unrelated.status_code == 200
                and unrelated.json().get("is_duplicate") is False
            )
            _record(
                "duplicate_questions",
                dup_res.status_code,
                (time.perf_counter() - t0) * 1000.0,
                dup_ok,
                {"matches": len(matches), "threshold": body.get("threshold_used")},
            )
    finally:
        model_manager.get_qdrant_client = original_getter
        memory_qdrant.close()

    return {
        "ready": True,
        "health": health,
        "validity_rate": json_validity_rate(outcomes),
        "citation_grounding_rate": tutor_citation_rate,
        "latency_ms": latency_summary(latencies),
        "steps": steps,
    }


def main() -> None:
    report = asyncio.run(run_live_smoke())
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
