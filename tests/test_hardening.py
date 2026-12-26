from __future__ import annotations

import json
import math
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.core.exceptions import ModelConnectionError
from app.core.model_manager import model_manager
from app.evaluation.benchmarks import BenchmarkCase, run_latency_benchmark
from app.evaluation.metrics import (
    citation_grounding_rate,
    json_validity_rate,
    latency_summary,
    mean_reciprocal_rank,
    retrieval_hit_rate,
)
from app.main import reset_rate_limiter
from app.models.embeddings import Embeddings
from app.rag.retriever import hybrid_rrf_rerank
from tests.conftest import FakeQdrantClient, FakeRecord, MockEmbeddings, MockLLM


def _parse_sse(raw_body: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw_body.strip().split("\n\n"):
        event_name = ""
        data_line = ""
        for line in block.splitlines():
            if line.startswith("event: "):
                event_name = line[7:].strip()
            elif line.startswith("data: "):
                data_line = line[6:].strip()
        if event_name and data_line:
            events.append((event_name, json.loads(data_line)))
    return events


def test_cors_api_key_and_rate_limit_middleware(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reset_rate_limiter()
    preflight = client.options(
        "/health",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert preflight.status_code == 200
    assert preflight.headers.get("access-control-allow-origin") is not None

    monkeypatch.setattr(model_manager.settings, "SERVICE_API_KEY", "secret-token")
    assert client.get("/health").status_code == 200
    assert client.post("/summaries", json={"course_id": "missing"}).status_code == 401
    assert (
        client.post(
            "/summaries",
            json={"course_id": "missing"},
            headers={"X-API-Key": "wrong"},
        ).status_code
        == 401
    )
    assert (
        client.post(
            "/summaries",
            json={"course_id": "missing"},
            headers={"X-API-Key": "secret-token"},
        ).status_code
        == 404
    )

    monkeypatch.setattr(model_manager.settings, "SERVICE_API_KEY", "")
    monkeypatch.setattr(model_manager.settings, "RATE_LIMIT_REQUESTS", 2)
    monkeypatch.setattr(model_manager.settings, "RATE_LIMIT_WINDOW_SECONDS", 60)
    reset_rate_limiter()
    assert client.get("/").status_code == 200
    assert client.get("/").status_code == 200
    limited = client.get("/")
    assert limited.status_code == 429
    assert limited.headers.get("retry-after") == "60"
    assert client.get("/health").status_code == 200
    reset_rate_limiter()


def test_tutor_confidence_gate_blocks_out_of_syllabus_without_llm(
    client: TestClient,
    fake_qdrant: FakeQdrantClient,
    mock_llm: MockLLM,
    mock_embeddings: MockEmbeddings,
) -> None:
    fake_qdrant._collections[model_manager.settings.COURSE_COLLECTION_NAME] = [
        FakeRecord(
            id="vec-1",
            payload={
                "course_id": "ml_gate",
                "document_id": "doc1",
                "filename": "ML.pdf",
                "text": "Gradient descent minimizes loss.",
            },
            vector=[1.0, 0.0, 0.0, 0.0],
        )
    ]
    mock_embeddings.set_vector_fn(
        lambda _text: [math.cos(math.radians(85)), math.sin(math.radians(85)), 0.0, 0.0]
    )

    res = client.post(
        "/tutor",
        json={"course_id": "ml_gate", "question": "ما هي عاصمة فرنسا؟"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["reply"]["grounded_in_material"] is False
    assert "المواد المرفوعة" in body["reply"]["answer"]
    assert body["sources"] == []
    assert mock_llm.calls == []

    stream_res = client.post(
        "/tutor/stream",
        json={"course_id": "ml_gate", "question": "What is the capital of France?"},
    )
    assert stream_res.status_code == 200
    events = _parse_sse(stream_res.text)
    assert events[0][0] == "meta"
    assert events[0][1]["grounded_in_material"] is False
    assert events[-1] == ("done", {"done": True})
    assert mock_llm.calls == []

    missing = client.post(
        "/tutor",
        json={"course_id": "no_such_course", "question": "Anything?"},
    )
    assert missing.status_code == 404


def test_hybrid_rrf_boosts_exact_identifier_match() -> None:
    payloads = [
        {"id": "generic", "text": "Optimization algorithms update parameters during training."},
        {"id": "exact", "text": "AdamW decouples weight decay from gradient updates."},
        {"id": "partial", "text": "Weight regularization reduces overfitting in deep models."},
    ]
    ranked = hybrid_rrf_rerank("AdamW weight decay", payloads)
    assert ranked[0]["id"] == "exact"


def test_arabic_moderation_does_not_hit_false_context_limit(
    client: TestClient,
    mock_llm: MockLLM,
) -> None:
    mock_llm.set_json(
        {
            "action": "approve",
            "categories": [],
            "severity": "none",
            "confidence": 0.95,
            "reason": "سؤال دراسي واضح ومفيد.",
        }
    )
    arabic_post = "اشرح خطوة بخطوة كيف يعمل النزول التدريجي " * 30
    res = client.post("/community/moderate", json={"submission_text": arabic_post})
    assert res.status_code == 200
    assert res.json()["action"] == "approve"
    assert len(mock_llm.calls) == 1


def test_summary_model_override_forwarded_to_llm(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    mock_llm: MockLLM,
    valid_summary_payload: dict[str, Any],
) -> None:
    monkeypatch.setattr(model_manager.settings, "SUMMARY_MODEL", "custom-summary:7b")
    mock_llm.set_json(valid_summary_payload)
    res = client.post("/summaries", json={"course_id": "cs101"})
    assert res.status_code == 200
    assert mock_llm.calls[-1]["kwargs"].get("model") == "custom-summary:7b"


def test_performance_single_answer_arabic_summary_enforced(
    client: TestClient,
    mock_llm: MockLLM,
) -> None:
    mock_llm.set_json(
        {
            "summary": "أنت خبير متقن في هذا الموضوع!",
            "error_patterns": ["خطأ متكرر"],
            "recommendations": ["حل المزيد من الأمثلة."],
        }
    )
    res = client.post(
        "/analytics/performance",
        json={
            "course_id": "cs101",
            "target_language": "ar",
            "quiz_results": [
                {
                    "topic": "ML",
                    "question": "Is GD iterative?",
                    "question_type": "true_false",
                    "options": ["Yes", "No"],
                    "correct_answer": "Yes",
                    "student_answer": "No",
                    "difficulty": "easy",
                }
            ],
        },
    )
    assert res.status_code == 200
    feedback = res.json()["feedback"]
    assert "غير صحيحة" in feedback["summary"]
    assert "لا تكفي إجابة واحدة" in feedback["summary"]
    assert feedback["error_patterns"] == []


@pytest.mark.asyncio
async def test_embedding_fallback_rejects_dimension_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _OfflineOllama:
        def embed(self, **_kwargs: Any) -> Any:
            raise RuntimeError("offline")

        async def aembed(self, **_kwargs: Any) -> Any:
            raise RuntimeError("offline")

    class _CfgManager:
        settings = type(
            "Cfg",
            (),
            {
                "EMBEDDING_MODEL": "qwen3-embedding:0.6b",
                "EMBEDDING_FALLBACK_MODEL": "bge-small-en-v1.5",
                "EMBEDDING_EXPECTED_DIM": 1024,
            },
        )()

        def get_ollama_client(self) -> Any:
            return _OfflineOllama()

        def get_async_ollama_client(self) -> Any:
            return _OfflineOllama()

    monkeypatch.setattr(
        "app.models.embeddings._embed_with_st_sync",
        lambda texts, _model: [[0.1] * 384 for _ in texts],
    )
    emb = Embeddings(manager=_CfgManager())
    with pytest.raises(ModelConnectionError, match="dimension mismatch"):
        await emb.aembed("hello")


@pytest.mark.asyncio
async def test_evaluation_metrics_and_benchmarks() -> None:
    assert retrieval_hit_rate([["a", "b"], ["c", "d"]], [{"b"}, {"z"}]) == 0.5
    assert mean_reciprocal_rank([["a", "b"], ["z", "c"]], [{"b"}, {"z"}]) == 0.75
    assert citation_grounding_rate("Fact [Source 1] and [Source 2] bad [Source 9]", 2) == 0.6667
    assert json_validity_rate([True, True, False, True]) == 0.75
    summary = latency_summary([10.0, 20.0, 30.0, 100.0])
    assert summary["p50_ms"] == 20.0
    assert summary["max_ms"] == 100.0

    async def _runner(value: int) -> int:
        if value < 0:
            raise ValueError("bad")
        return value * 2

    bench = await run_latency_benchmark(
        _runner,
        [BenchmarkCase("ok", 2), BenchmarkCase("fail", -1)],
    )
    assert bench.total_cases == 2
    assert bench.succeeded == 1
    assert bench.failed == 1
    assert bench.validity_rate == 0.5


def test_health_details_and_module_facades(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.document_processing.chunker import split_text
    from app.document_processing.metadata import build_document_metadata
    from app.document_processing.parser import extract_youtube_video_id
    from app.rag.context_builder import extract_chunk_text
    from app.rag.vector_store import build_qdrant_filter

    assert extract_youtube_video_id("https://youtu.be/abc123DEF45") == "abc123DEF45"
    assert len(split_text("word " * 20, 40, 5)) >= 2
    meta = build_document_metadata(
        course_id="c1",
        document_id="d1",
        filename="f.txt",
        text="hello",
        chunk_index=0,
        ingestion_version="v1",
    )
    assert extract_chunk_text(meta) == "hello"
    assert build_qdrant_filter("c1", "d1").must is not None

    async def _healthy() -> dict[str, Any]:
        return {
            "ollama": {"connected": True, "models": {}},
            "qdrant": {"connected": True, "mode": "local"},
        }

    async def _degraded() -> dict[str, Any]:
        return {
            "ollama": {"connected": False, "error": "offline"},
            "qdrant": {"connected": True, "mode": "local"},
        }

    monkeypatch.setattr(model_manager, "async_health_status", _healthy)
    ok_res = client.get("/health/details")
    assert ok_res.status_code == 200
    assert ok_res.json()["status"] == "ok"

    monkeypatch.setattr(model_manager, "async_health_status", _degraded)
    deg_res = client.get("/health/details")
    assert deg_res.status_code == 200
    assert deg_res.json()["status"] == "degraded"


@pytest.mark.asyncio
async def test_live_smoke_reports_not_ready_when_ollama_offline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.evaluation.live_smoke import run_live_smoke

    async def _offline() -> dict[str, Any]:
        return {
            "ollama": {"connected": False, "models": {}, "error": "unreachable"},
            "qdrant": {"connected": True, "mode": "local", "error": None},
        }

    monkeypatch.setattr(model_manager, "async_health_status", _offline)
    report = await run_live_smoke()
    assert report["ready"] is False
    assert report["steps"] == []
    assert report["instructions"]
