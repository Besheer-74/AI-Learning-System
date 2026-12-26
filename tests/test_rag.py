from __future__ import annotations

import asyncio
import math
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import AsyncMock
from uuid import NAMESPACE_URL, uuid5

import pytest
from fastapi.testclient import TestClient
from httpx import Headers
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse
from qdrant_client.models import Distance, PointStruct, VectorParams

from app.core.exceptions import ModelConnectionError, VectorStoreError
from app.core.model_manager import model_manager
from app.models.embeddings import Embeddings
from app.schemas.community import (
    CommunityQuestionDeleteResponse,
    CommunityQuestionIndexResponse,
    DuplicateQuestionsResponse,
)
from app.workflows import duplicate_questions as duplicates
from tests.conftest import MockEmbeddings


def _vec_from_angle(degrees: float) -> list[float]:
    radians = math.radians(degrees)
    return [math.cos(radians), math.sin(radians), 0.0, 0.0]


def _install_semantic_map(mock_embeddings: MockEmbeddings, mapping: dict[str, list[float]]) -> None:
    normalized = {duplicates.format_question_for_embedding(key): vec for key, vec in mapping.items()}

    def _embed(text: str) -> list[float]:
        for key, vec in normalized.items():
            if key in text:
                return vec
        return [0.0, 0.0, 1.0, 0.0]

    mock_embeddings.set_vector_fn(_embed)


def test_detects_paraphrased_english_duplicates_sorted(
    client: TestClient,
    mock_embeddings: MockEmbeddings,
) -> None:
    _install_semantic_map(
        mock_embeddings,
        {
            "How does gradient descent update weights?": _vec_from_angle(0),
            "Explain the weight update rule in GD": _vec_from_angle(10),
            "What is the role of learning rate in optimization?": _vec_from_angle(25),
            "How do I invert a matrix?": _vec_from_angle(85),
        },
    )

    items = [
        ("q-mid", "What is the role of learning rate in optimization?", "Optimization"),
        ("q-high", "Explain the weight update rule in GD", "Optimization"),
        ("q-low", "How do I invert a matrix?", "Linear Algebra"),
    ]
    for qid, text, topic in items:
        res = client.post(
            "/community/questions",
            json={"course_id": "ml101", "question_id": qid, "question": text, "topic": topic},
        )
        assert res.status_code == 201
        assert CommunityQuestionIndexResponse.model_validate(res.json()).indexed is True

    response = client.post(
        "/community/duplicate-questions",
        json={"course_id": "ml101", "question": "How does gradient descent update weights?"},
    )
    assert response.status_code == 200
    parsed = DuplicateQuestionsResponse.model_validate(response.json())
    assert parsed.is_duplicate is True
    assert parsed.threshold_used == 0.85
    assert parsed.total_matches == 2
    assert [m.question_id for m in parsed.similar_questions] == ["q-high", "q-mid"]
    assert parsed.similar_questions[0].similarity_score == round(math.cos(math.radians(10)), 4)
    assert parsed.similar_questions[0].similarity_percent == round(
        math.cos(math.radians(10)) * 100, 2
    )
    assert parsed.similar_questions[1].similarity_score == round(math.cos(math.radians(25)), 4)
    assert all(m.is_duplicate for m in parsed.similar_questions)


def test_detects_paraphrased_arabic_duplicates(
    client: TestClient,
    mock_embeddings: MockEmbeddings,
) -> None:
    _install_semantic_map(
        mock_embeddings,
        {
            "إزاي النزول التدريجي بيحدث الأوزان؟": _vec_from_angle(0),
            "ما هي طريقة تحديث الأوزان في خوارزمية gradient descent؟": _vec_from_angle(12),
        },
    )
    client.post(
        "/community/questions",
        json={
            "course_id": "ml101",
            "question_id": "ar-1",
            "question": "ما هي طريقة تحديث الأوزان في خوارزمية gradient descent؟",
            "topic": "Optimization",
        },
    )
    res = client.post(
        "/community/duplicate-questions",
        json={"course_id": "ml101", "question": "إزاي النزول التدريجي بيحدث الأوزان؟"},
    )
    assert res.status_code == 200
    parsed = DuplicateQuestionsResponse.model_validate(res.json())
    assert parsed.is_duplicate is True
    assert parsed.total_matches == 1
    assert parsed.similar_questions[0].question_id == "ar-1"
    assert parsed.similar_questions[0].similarity_percent == round(
        math.cos(math.radians(12)) * 100, 2
    )


def test_threshold_filtering_default_and_custom(
    client: TestClient,
    mock_embeddings: MockEmbeddings,
) -> None:
    _install_semantic_map(
        mock_embeddings,
        {
            "query": _vec_from_angle(0),
            "moderate": _vec_from_angle(43.95),
        },
    )
    client.post(
        "/community/questions",
        json={"course_id": "cs101", "question_id": "q-mod", "question": "moderate question"},
    )

    default_res = client.post(
        "/community/duplicate-questions",
        json={"course_id": "cs101", "question": "query question"},
    )
    assert default_res.status_code == 200
    assert default_res.json()["is_duplicate"] is False
    assert default_res.json()["total_matches"] == 0
    assert default_res.json()["similar_questions"] == []

    custom_res = client.post(
        "/community/duplicate-questions",
        json={
            "course_id": "cs101",
            "question": "query question",
            "similarity_threshold": 0.70,
        },
    )
    assert custom_res.status_code == 200
    parsed = DuplicateQuestionsResponse.model_validate(custom_res.json())
    assert parsed.is_duplicate is True
    assert parsed.threshold_used == 0.70
    assert parsed.total_matches == 1
    assert parsed.similar_questions[0].question_id == "q-mod"


def test_course_isolation_topic_filter_and_exclude_self(
    client: TestClient,
    mock_embeddings: MockEmbeddings,
) -> None:
    _install_semantic_map(
        mock_embeddings,
        {
            "same": _vec_from_angle(0),
        },
    )
    for course, qid, topic in [
        ("cs101", "self-q", "Loops"),
        ("cs101", "other-loop", "Loops"),
        ("cs101", "other-topic", "Recursion"),
        ("cs102", "other-course", "Loops"),
    ]:
        client.post(
            "/community/questions",
            json={
                "course_id": course,
                "question_id": qid,
                "question": f"same text {qid}",
                "topic": topic,
            },
        )

    res = client.post(
        "/community/duplicate-questions",
        json={
            "course_id": "cs101",
            "question": "same text edited",
            "topic": "Loops",
            "exclude_question_id": "self-q",
        },
    )
    assert res.status_code == 200
    parsed = DuplicateQuestionsResponse.model_validate(res.json())
    assert [m.question_id for m in parsed.similar_questions] == ["other-loop"]


def test_missing_community_collection_returns_empty_200(client: TestClient, mock_embeddings) -> None:
    mock_embeddings.set_error(ModelConnectionError("Embedding service offline"))
    res = client.post(
        "/community/duplicate-questions",
        json={"course_id": "cs101", "question": "Is there any similar question yet?"},
    )
    assert res.status_code == 200
    assert not mock_embeddings.aembed_calls
    assert res.json() == {
        "course_id": "cs101",
        "is_duplicate": False,
        "threshold_used": 0.85,
        "total_matches": 0,
        "similar_questions": [],
    }


def test_reindex_is_idempotent_and_delete_removes_question(
    client: TestClient,
    mock_embeddings: MockEmbeddings,
) -> None:
    mock_embeddings.set_vector_fn(lambda _text: _vec_from_angle(0))
    first = client.post(
        "/community/questions",
        json={"course_id": "cs101", "question_id": "q1", "question": "Original wording"},
    )
    assert first.status_code == 201
    second = client.post(
        "/community/questions",
        json={
            "course_id": "cs101",
            "question_id": "q1",
            "question": "Updated wording",
            "body": "Extra detail",
        },
    )
    assert second.status_code == 201

    search = client.post(
        "/community/duplicate-questions",
        json={"course_id": "cs101", "question": "Check duplicates"},
    ).json()
    assert search["total_matches"] == 1
    assert search["similar_questions"][0]["question"] == "Updated wording"
    assert search["similar_questions"][0]["body"] == "Extra detail"

    deleted = client.delete("/community/questions/q1", params={"course_id": "cs101"})
    assert deleted.status_code == 200
    assert CommunityQuestionDeleteResponse.model_validate(deleted.json()).deleted is True

    after_delete = client.post(
        "/community/duplicate-questions",
        json={"course_id": "cs101", "question": "Check duplicates"},
    ).json()
    assert after_delete["total_matches"] == 0
    assert after_delete["is_duplicate"] is False


@pytest.mark.parametrize(
    "payload",
    [
        {"course_id": "cs101", "question": "   "},
        {"course_id": "  ", "question": "Valid question?"},
        {"course_id": "cs101", "question": "Valid?", "similarity_threshold": 1.5},
        {"course_id": "cs101", "question": "Valid?", "top_k": 0},
    ],
)
def test_invalid_duplicate_requests_return_422(client: TestClient, payload: dict[str, object]) -> None:
    res = client.post("/community/duplicate-questions", json=payload)
    assert res.status_code == 422


def test_blank_delete_params_return_422(client: TestClient) -> None:
    res = client.delete("/community/questions/q1", params={"course_id": "   "})
    assert res.status_code == 422


def test_embedding_and_qdrant_failures_return_503(
    client: TestClient,
    fake_qdrant,
    mock_embeddings: MockEmbeddings,
) -> None:
    fake_qdrant.create_collection(model_manager.settings.COMMUNITY_COLLECTION_NAME)
    mock_embeddings.set_error(ModelConnectionError("Embedding service offline"))
    emb_res = client.post(
        "/community/duplicate-questions",
        json={"course_id": "cs101", "question": "What is overfitting?"},
    )
    assert emb_res.status_code == 503

    mock_embeddings.set_error(None)
    fake_qdrant.set_error(VectorStoreError("Qdrant down"))
    qdrant_res = client.post(
        "/community/duplicate-questions",
        json={"course_id": "cs101", "question": "What is overfitting?"},
    )
    assert qdrant_res.status_code == 503


def test_in_memory_qdrant_end_to_end_cosine_and_clamping(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    mock_embeddings: MockEmbeddings,
) -> None:
    memory_qdrant = QdrantClient(":memory:")
    monkeypatch.setattr(model_manager, "get_qdrant_client", lambda: memory_qdrant)
    try:
        _install_semantic_map(
            mock_embeddings,
            {
                "exact": _vec_from_angle(0),
                "near": _vec_from_angle(15),
                "far": _vec_from_angle(80),
            },
        )
        for course, qid, text, topic in [
            ("ml101", "q-exact", "exact question", "Basics"),
            ("ml101", "q-near", "near question", "Basics"),
            ("ml101", "q-far", "far question", "Basics"),
            ("ml101", "q-other-topic", "exact other topic", "Advanced"),
            ("ml202", "q-other-course", "exact other course", "Basics"),
        ]:
            res = client.post(
                "/community/questions",
                json={"course_id": course, "question_id": qid, "question": text, "topic": topic},
            )
            assert res.status_code == 201

        res = client.post(
            "/community/duplicate-questions",
            json={
                "course_id": "ml101",
                "question": "exact query",
                "topic": "Basics",
                "similarity_threshold": 0.85,
            },
        )
        assert res.status_code == 200
        parsed = DuplicateQuestionsResponse.model_validate(res.json())
        assert [m.question_id for m in parsed.similar_questions] == ["q-exact", "q-near"]
        assert parsed.similar_questions[0].similarity_score == 1.0
        assert parsed.similar_questions[0].similarity_percent == 100.0
        assert parsed.similar_questions[1].similarity_score == round(
            math.cos(math.radians(15)), 4
        )

        excluded = client.post(
            "/community/duplicate-questions",
            json={
                "course_id": "ml101",
                "question": "exact query",
                "topic": "Basics",
                "exclude_question_id": "q-exact",
            },
        ).json()
        assert [m["question_id"] for m in excluded["similar_questions"]] == ["q-near"]

        del_res = client.delete("/community/questions/q-exact", params={"course_id": "ml101"})
        assert del_res.status_code == 200
        assert del_res.json()["deleted"] is True

        after_del = client.post(
            "/community/duplicate-questions",
            json={"course_id": "ml101", "question": "exact query", "topic": "Basics"},
        ).json()
        assert [m["question_id"] for m in after_del["similar_questions"]] == ["q-near"]
    finally:
        memory_qdrant.close()


def _add(client, course="cs", qid="q1", text="How do lists work?"):
    return client.post("/community/questions", json={
        "course_id": course, "question_id": qid, "question": text,
    })


def _search(client, course="cs", text="How do lists work?", **options):
    return client.post("/community/duplicate-questions", json={
        "course_id": course, "question": text, **options,
    })


@pytest.fixture
def memory_index(monkeypatch):
    db = QdrantClient(":memory:")
    monkeypatch.setattr(model_manager, "get_qdrant_client", lambda: db)
    monkeypatch.setattr(model_manager.settings, "QDRANT_USE_LOCAL_DISK", True)
    try:
        yield db
    finally:
        db.close()


def test_slash_ids_isolate_courses_and_migrate_existing_questions(client, memory_index):
    name = model_manager.settings.COMMUNITY_COLLECTION_NAME
    memory_index.create_collection(name, vectors_config=VectorParams(size=4, distance=Distance.COSINE))
    old_id = str(uuid5(NAMESPACE_URL, "community/a/b/c"))
    memory_index.upsert(name, points=[PointStruct(
        id=old_id, vector=[0.1, 0.2, 0.3, 0.4],
        payload={"course_id": "a/b", "question_id": "c", "question": "Original"},
    )])
    assert _add(client, "a", "b/c").status_code == 201
    assert _search(client, "a/b").json()["similar_questions"][0]["question"] == "Original"
    assert _add(client, "a/b", "c", "Updated").status_code == 201
    assert _search(client, "a/b").json()["total_matches"] == 1
    assert memory_index.count(name).count == 2
    assert not memory_index.retrieve(name, ids=[old_id])
    path = "/community/questions/b%2Fc"
    assert not client.delete(path, params={"course_id": "other"}).json()["deleted"]
    assert client.delete(path, params={"course_id": "a"}).json()["deleted"]
    assert not client.delete(path, params={"course_id": "a"}).json()["deleted"]
    assert not _search(client, "a").json()["is_duplicate"]
    assert _search(client, "a/b").json()["similar_questions"][0]["question"] == "Updated"


def test_parallel_first_writes_and_deletes(client, memory_index):
    with ThreadPoolExecutor(max_workers=8) as pool:
        responses = list(pool.map(lambda i: _add(client, qid=f"q{i}"), range(16)))
        assert all(response.status_code == 201 for response in responses)
        assert _search(client, top_k=20).json()["total_matches"] == 16
        path = "/community/questions/q1"
        deletes = list(pool.map(lambda _: client.delete(path, params={"course_id": "cs"}), range(4)))
    assert sum(r.json()["deleted"] for r in deletes) == 1
    assert _search(client, top_k=20).json()["total_matches"] == 15


@pytest.mark.parametrize("code", [409, 500])
def test_remote_create_conflict_preserves_other_errors(client, fake_qdrant, monkeypatch, code):
    original = fake_qdrant.create_collection

    def create(**kwargs):
        original(**kwargs)
        raise UnexpectedResponse(code, "Create failed", b"", Headers())

    monkeypatch.setattr(fake_qdrant, "create_collection", create)
    assert _add(client).status_code == (201 if code == 409 else 503)


def test_exact_threshold_and_top_k(client, memory_index, mock_embeddings):
    mock_embeddings.set_vector_fn(lambda _: [1.0, 0.0])
    for i in range(4):
        assert _add(client, qid=f"q{i}").status_code == 201
    result = _search(client, similarity_threshold=1, top_k=2, exclude_question_id="q1").json()
    assert result["total_matches"] == 2
    assert all(item["question_id"] != "q1" for item in result["similar_questions"])
    assert all(item["similarity_score"] == 1 for item in result["similar_questions"])


@pytest.mark.parametrize("bad_vector", [[], [0.0, 0.0], [math.nan, 1.0], [1.0, math.inf]])
def test_invalid_vectors_never_overwrite_valid_questions(
    client, mock_embeddings, fake_qdrant, monkeypatch, bad_vector,
):
    monkeypatch.setattr(duplicates, "_cpu_until", 0.0)
    assert _add(client).status_code == 201
    mock_embeddings.set_vector_fn(lambda _: bad_vector)
    assert _add(client, text="Invalid update").status_code == 502
    assert _search(client).status_code == 502
    assert len(fake_qdrant.upserted_points) == 1
    assert mock_embeddings.cpu_only_calls == [False, False, True, False, True]


def test_retries_invalid_ollama_vector_on_cpu_and_recovers(client, monkeypatch):
    now = 1000.0
    monkeypatch.setattr(duplicates, "monotonic", lambda: now)
    monkeypatch.setattr(duplicates, "_cpu_until", 0.0)
    monkeypatch.setattr(duplicates, "embeddings", Embeddings(model_manager))
    good = {"embeddings": [[1.0, 0.0]]}
    ollama = AsyncMock()
    ollama.embed.side_effect = [{"embeddings": [[0.0, 0.0]]}, good, good, good]
    monkeypatch.setattr(model_manager, "get_async_ollama_client", lambda: ollama)
    assert _add(client).status_code == 201
    assert _search(client).json()["is_duplicate"]
    now += duplicates._CPU_RETRY_SECONDS
    assert _search(client).json()["is_duplicate"]
    calls = [call.kwargs for call in ollama.embed.await_args_list]
    assert [c.get("options") for c in calls] == [None, {"num_gpu": 0}, {"num_gpu": 0}, None]
    assert all(c["model"] == model_manager.settings.EMBEDDING_MODEL for c in calls)


def test_wrong_embedding_dimension_cannot_create_index(client, monkeypatch, fake_qdrant):
    monkeypatch.setattr(model_manager.settings, "EMBEDDING_EXPECTED_DIM", 1024)
    assert _add(client).status_code == 502
    assert not fake_qdrant.collection_exists(model_manager.settings.COMMUNITY_COLLECTION_NAME)


def test_question_index_does_not_mix_embedding_models(client, monkeypatch):
    service = Embeddings(model_manager)
    fallback = AsyncMock(return_value=[[1.0, 0.0]])
    monkeypatch.setattr(service, "_try_fallback_async", fallback)
    monkeypatch.setattr(duplicates, "embeddings", service)
    ollama = AsyncMock()
    ollama.embed.side_effect = ConnectionError("offline")
    monkeypatch.setattr(model_manager, "get_async_ollama_client", lambda: ollama)
    assert _add(client).status_code == 503
    fallback.assert_not_awaited()
    assert asyncio.run(service.aembed("Course notes")) == [1.0, 0.0]
    fallback.assert_awaited_once()


@pytest.mark.parametrize("first,second", [
    ("Sort a list in ascending order", "Sort a list in descending order"),
    ("Find the time complexity", "Find the space complexity"),
    ("Calculate the area of a circle", "Calculate the perimeter of a circle"),
    ("Convert a string to an integer", "Convert an integer to a string"),
])
def test_different_operations_do_not_hide_a_valid_match(client, mock_embeddings, first, second):
    mock_embeddings.set_vector_fn(lambda text: _vec_from_angle(10 if text.startswith("Please") else 0))
    assert _add(client, qid="opposite", text=second).status_code == 201
    assert not _search(client, text=first).json()["is_duplicate"]
    assert _add(client, qid="same", text="Please " + first).status_code == 201
    result = _search(client, text=first, top_k=1).json()
    assert [item["question_id"] for item in result["similar_questions"]] == ["same"]


def test_duplicate_preprocessing_preserves_original_text(client, mock_embeddings):
    text = "Explain the weight update rule in GD"
    assert _add(client, text=text).status_code == 201
    assert mock_embeddings.aembed_calls == ["Explain the weight update rule in gradient descent"]
    assert _search(client, text=text).json()["similar_questions"][0]["question"] == text
    assert duplicates.format_question_for_embedding("What is GD in football?") == "What is GD in football?"
    assert not duplicates._different_operations("Compare minimum and maximum", "Maximum vs minimum")
