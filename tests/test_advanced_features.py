from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.core.model_manager import model_manager
from app.models.embeddings import Embeddings
from app.rag.retriever import reranker
from app.schemas.document import YouTubeIngestionResponse
from app.schemas.flashcards import (
    FlashcardReviewResponse,
    FlashcardsResponse,
    NextDueFlashcardResponse,
)
from app.schemas.summary import SummaryResponse
from app.schemas.tutor import TutorResponse
from app.workflows import ingestion as ingestion_workflow
from app.workflows.jobs import job_manager
from tests.conftest import FakeQdrantClient, FakeRecord, MockEmbeddings, MockLLM


class _FakeCrossEncoder:
    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        scores: list[float] = []
        for _, text in pairs:
            if "learning rate" in text.lower():
                scores.append(0.99)
            else:
                scores.append(0.10)
        return scores


def _parse_sse(body: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in body.strip().split("\n\n"):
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


def test_tutor_uses_reranker_and_injects_course_summary_only_once(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    fake_qdrant: FakeQdrantClient,
    mock_llm: MockLLM,
    valid_tutor_payload: dict[str, Any],
) -> None:
    fake_qdrant._collections[model_manager.settings.COURSE_COLLECTION_NAME].append(
        FakeRecord(
            id="course-summary-1",
            payload={
                "course_id": "cs101",
                "document_id": "__course_summary__",
                "type": "course_summary",
                "text": "High-level course overview of optimization.",
            },
        )
    )
    monkeypatch.setattr(reranker, "_load_model", lambda: _FakeCrossEncoder())
    mock_llm.set_json(valid_tutor_payload)

    response = client.post(
        "/tutor",
        json={
            "course_id": "cs101",
            "question": "How does learning rate behave?",
            "include_summary": True,
            "use_reranker": True,
        },
    )
    assert response.status_code == 200
    parsed = TutorResponse.model_validate(response.json())
    assert parsed.reranked is True
    assert parsed.used_summary is True
    prompt_user = mock_llm.calls[-1]["messages"][1]["content"]
    assert "[Course Summary]" in prompt_user
    assert "High-level course overview of optimization." in prompt_user
    assert prompt_user.count("High-level course overview of optimization.") == 1


def test_tutor_reranker_falls_back_when_model_unavailable(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    mock_llm: MockLLM,
    valid_tutor_payload: dict[str, Any],
) -> None:
    monkeypatch.setattr(reranker, "_load_model", lambda: None)
    mock_llm.set_json(valid_tutor_payload)

    response = client.post(
        "/tutor",
        json={
            "course_id": "cs101",
            "question": "What is gradient descent?",
            "include_summary": False,
            "use_reranker": True,
        },
    )
    assert response.status_code == 200
    parsed = TutorResponse.model_validate(response.json())
    assert parsed.reranked is False
    assert parsed.used_summary is False


def test_tutor_stream_emits_sse_events_and_handles_missing_course(
    client: TestClient,
    mock_llm: MockLLM,
) -> None:
    mock_llm.set_raw("Gradient descent moves downhill [Source 1].")
    response = client.post(
        "/tutor/stream",
        json={"course_id": "cs101", "question": "Explain gradient descent"},
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["x-accel-buffering"] == "no"
    events = _parse_sse(response.text)
    assert events[0][0] == "meta"
    assert events[0][1]["sources"] == ["Lecture1.pdf (p. 5)"]
    token_text = "".join(data["token"] for name, data in events if name == "token")
    assert "Gradient descent moves downhill" in token_text
    assert events[-1] == ("done", {"done": True})

    missing = client.post(
        "/tutor/stream",
        json={"course_id": "missing_course", "question": "Anything?"},
    )
    assert missing.status_code == 404


def test_summary_map_reduce_and_save_course_summary(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    fake_qdrant: FakeQdrantClient,
    mock_llm: MockLLM,
    valid_summary_payload: dict[str, Any],
) -> None:
    long_text = " ".join(["Optimization updates parameters smoothly."] * 250)
    fake_qdrant._collections[model_manager.settings.COURSE_COLLECTION_NAME].append(
        FakeRecord(
            id="long-chunk",
            payload={
                "course_id": "ml_long",
                "document_id": "doc-long",
                "filename": "LongLecture.pdf",
                "page_number": 1,
                "chunk_index": 0,
                "text": long_text,
            },
        )
    )
    monkeypatch.setattr(model_manager.settings, "MAP_REDUCE_TRIGGER_CHARS", 500)
    monkeypatch.setattr(model_manager.settings, "MAP_REDUCE_WINDOW_CHARS", 1500)
    monkeypatch.setattr(model_manager.settings, "MAP_REDUCE_OVERLAP_CHARS", 100)

    call_count = {"n": 0}

    async def _smart_agenerate(messages: Any, **kwargs: Any) -> str:
        call_count["n"] += 1
        if kwargs.get("json_schema") is not None:
            return json.dumps(valid_summary_payload)
        return "- Core point from window"

    monkeypatch.setattr("app.models.llm.llm.agenerate", _smart_agenerate)
    response = client.post(
        "/summaries",
        json={"course_id": "ml_long", "save_course_summary": True},
    )
    assert response.status_code == 200
    parsed = SummaryResponse.model_validate(response.json())
    assert parsed.used_map_reduce is True
    assert parsed.windows_summarized > 1
    assert call_count["n"] == parsed.windows_summarized + 1
    stored_summaries = [
        rec
        for rec in fake_qdrant._collections[model_manager.settings.COURSE_COLLECTION_NAME]
        if rec.payload.get("type") == "course_summary"
        and rec.payload.get("course_id") == "ml_long"
    ]
    assert len(stored_summaries) == 1


def test_youtube_ingestion_captions_whisper_fallback_and_validation(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    fake_qdrant: FakeQdrantClient,
    mock_llm: MockLLM,
    valid_summary_payload: dict[str, Any],
) -> None:
    monkeypatch.setattr(
        ingestion_workflow,
        "_fetch_youtube_captions",
        lambda vid, langs: f"Transcript for {vid} covers backpropagation and chain rule.",
    )
    mock_llm.set_json(valid_summary_payload)

    ok_res = client.post(
        "/documents/youtube",
        json={
            "course_id": "ml202",
            "url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            "summarize": True,
        },
    )
    assert ok_res.status_code == 201
    parsed = YouTubeIngestionResponse.model_validate(ok_res.json())
    assert parsed.transcript_source == "captions"
    assert parsed.video_id == "dQw4w9WgXcQ"
    assert parsed.chunks_created == 1
    assert parsed.summary is not None
    assert len(fake_qdrant.upserted_points) >= 1

    def _fail_captions(_vid: str, _langs: list[str]) -> str:
        raise RuntimeError("No captions")

    monkeypatch.setattr(ingestion_workflow, "_fetch_youtube_captions", _fail_captions)
    monkeypatch.setattr(
        ingestion_workflow,
        "_transcribe_youtube_audio",
        lambda _url: "Audio transcription from Whisper fallback.",
    )
    fallback_res = client.post(
        "/documents/youtube",
        json={
            "course_id": "ml202",
            "url": "https://youtu.be/abc123DEF45",
        },
    )
    assert fallback_res.status_code == 201
    assert fallback_res.json()["transcript_source"] == "whisper"

    bad_url = client.post(
        "/documents/youtube",
        json={"course_id": "ml202", "url": "https://example.com/not-youtube"},
    )
    assert bad_url.status_code == 422


def test_delete_document_and_course_vectors(
    client: TestClient,
    fake_qdrant: FakeQdrantClient,
) -> None:
    client.post(
        "/documents",
        data={"course_id": "cs300", "document_id": "d1"},
        files={"file": ("d1.txt", b"First lecture content.", "text/plain")},
    )
    client.post(
        "/documents",
        data={"course_id": "cs300", "document_id": "d2"},
        files={"file": ("d2.txt", b"Second lecture content.", "text/plain")},
    )

    bad_del = client.delete("/documents/d1", params={"course_id": "   "})
    assert bad_del.status_code == 422

    one_del = client.delete("/documents/d1", params={"course_id": "cs300"})
    assert one_del.status_code == 200
    assert one_del.json()["deleted"] is True
    remaining = [
        rec.payload.get("document_id")
        for rec in fake_qdrant._collections[model_manager.settings.COURSE_COLLECTION_NAME]
        if rec.payload.get("course_id") == "cs300"
    ]
    assert remaining == ["d2"]

    all_del = client.delete("/documents", params={"course_id": "cs300"})
    assert all_del.status_code == 200
    assert all_del.json()["deleted"] is True
    remaining_after = [
        rec
        for rec in fake_qdrant._collections[model_manager.settings.COURSE_COLLECTION_NAME]
        if rec.payload.get("course_id") == "cs300"
    ]
    assert remaining_after == []


def test_flashcards_deduplication_and_leitner_boxes(
    client: TestClient,
    mock_llm: MockLLM,
) -> None:
    mock_llm.set_json(
        {
            "title": "ML Cards",
            "cards": [
                {"front": "What is Gradient Descent?", "back": "Optimization method."},
                {"front": "What is gradient descent", "back": "Duplicate inside batch."},
                {"front": "ما هو معدل التعلم؟", "back": "حجم الخطوة."},
                {"front": "What is overfitting?", "back": "Memorizing training noise."},
            ],
        }
    )
    response = client.post(
        "/flashcards",
        json={
            "course_id": "cs101",
            "num_cards": 4,
            "existing_fronts": ["ما هو معدل التعلم"],
            "deduplicate": True,
        },
    )
    assert response.status_code == 200
    parsed = FlashcardsResponse.model_validate(response.json())
    assert parsed.duplicates_removed == 2
    assert [c.front for c in parsed.flashcards.cards] == [
        "What is Gradient Descent?",
        "What is overfitting?",
    ]

    reviewed_at = datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc)
    adv = client.post(
        "/flashcards/review",
        json={
            "card_id": "c1",
            "current_box": 2,
            "correct": True,
            "reviewed_at": reviewed_at.isoformat(),
        },
    )
    assert adv.status_code == 200
    adv_parsed = FlashcardReviewResponse.model_validate(adv.json())
    assert adv_parsed.next_box == 3
    assert adv_parsed.interval_days == 4
    assert adv_parsed.next_due_at == reviewed_at + timedelta(days=4)
    assert adv_parsed.mastered is False

    reset = client.post(
        "/flashcards/review",
        json={
            "card_id": "c1",
            "current_box": 4,
            "correct": False,
            "reviewed_at": reviewed_at.isoformat(),
        },
    )
    assert reset.status_code == 200
    assert reset.json()["next_box"] == 1
    assert reset.json()["interval_days"] == 1

    due_res = client.post(
        "/flashcards/next-due",
        json={
            "now": reviewed_at.isoformat(),
            "cards": [
                {
                    "card_id": "c-box3",
                    "front": "F1",
                    "back": "B1",
                    "box": 3,
                    "next_due_at": (reviewed_at - timedelta(days=2)).isoformat(),
                },
                {
                    "card_id": "c-box1",
                    "front": "F2",
                    "back": "B2",
                    "box": 1,
                    "next_due_at": (reviewed_at - timedelta(hours=1)).isoformat(),
                },
                {
                    "card_id": "c-future",
                    "front": "F3",
                    "back": "B3",
                    "box": 5,
                    "next_due_at": (reviewed_at + timedelta(days=5)).isoformat(),
                },
            ],
        },
    )
    assert due_res.status_code == 200
    due_parsed = NextDueFlashcardResponse.model_validate(due_res.json())
    assert due_parsed.is_due is True
    assert due_parsed.due_count == 2
    assert due_parsed.card is not None and due_parsed.card.card_id == "c-box1"
    assert due_parsed.box_counts == {1: 1, 2: 0, 3: 1, 4: 0, 5: 1}


@pytest.mark.asyncio
async def test_embeddings_local_fallback_when_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _BrokenOllama:
        def embed(self, **_kwargs: Any) -> Any:
            raise RuntimeError("Ollama offline")

        async def aembed(self, **_kwargs: Any) -> Any:
            raise RuntimeError("Ollama offline")

    class _FakeManager:
        def __init__(self, fallback_model: str) -> None:
            self.settings = type(
                "Cfg",
                (),
                {
                    "EMBEDDING_MODEL": "qwen3-embedding:0.6b",
                    "EMBEDDING_FALLBACK_MODEL": fallback_model,
                },
            )()

        def get_ollama_client(self) -> Any:
            return _BrokenOllama()

        def get_async_ollama_client(self) -> Any:
            return _BrokenOllama()

    monkeypatch.setattr(
        "app.models.embeddings._embed_with_st_sync",
        lambda texts, _name: [[0.5, 0.5, 0.5] for _ in texts],
    )
    emb_with_fallback = Embeddings(manager=_FakeManager("bge-small-en-v1.5"))
    assert emb_with_fallback.embed("hello world") == [0.5, 0.5, 0.5]
    assert await emb_with_fallback.aembed("hello world") == [0.5, 0.5, 0.5]

    emb_without_fallback = Embeddings(manager=_FakeManager(""))
    with pytest.raises(Exception):
        emb_without_fallback.embed("hello world")


def test_background_jobs_lifecycle_and_404(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    mock_llm: MockLLM,
    valid_summary_payload: dict[str, Any],
) -> None:
    job_manager.clear()
    mock_llm.set_json(valid_summary_payload)

    submit = client.post("/jobs/summaries", json={"course_id": "cs101"})
    assert submit.status_code == 202
    job_id = submit.json()["job_id"]

    status_body: dict[str, Any] = {}
    for _ in range(50):
        poll = client.get(f"/jobs/{job_id}")
        assert poll.status_code == 200
        status_body = poll.json()
        if status_body["status"] in {"succeeded", "failed"}:
            break
        time.sleep(0.01)

    assert status_body["status"] == "succeeded"
    assert status_body["result"]["summary"]["title"] == valid_summary_payload["title"]

    monkeypatch.setattr(
        ingestion_workflow,
        "_fetch_youtube_captions",
        lambda vid, _langs: f"Lecture transcript for {vid}.",
    )
    yt_submit = client.post(
        "/jobs/ingest/youtube",
        json={"course_id": "cs101", "url": "https://www.youtube.com/watch?v=xyz987ABC12"},
    )
    assert yt_submit.status_code == 202
    yt_job_id = yt_submit.json()["job_id"]
    yt_body: dict[str, Any] = {}
    for _ in range(50):
        poll = client.get(f"/jobs/{yt_job_id}")
        assert poll.status_code == 200
        yt_body = poll.json()
        if yt_body["status"] in {"succeeded", "failed"}:
            break
        time.sleep(0.01)
    assert yt_body["status"] == "succeeded"
    assert yt_body["result"]["video_id"] == "xyz987ABC12"

    missing = client.get("/jobs/non-existent-id")
    assert missing.status_code == 404
