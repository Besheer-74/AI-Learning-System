from __future__ import annotations

import json
import math
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.core.model_manager import model_manager
from app.main import app
from app.models.embeddings import embeddings
from app.models.llm import llm


@dataclass(slots=True)
class FakeRecord:
    id: str
    payload: dict[str, Any]
    vector: list[float] | None = None
    score: float = 1.0


@dataclass(slots=True)
class FakeQueryResponse:
    points: list[FakeRecord]


class FakeQdrantClient:
    def __init__(self) -> None:
        self._collections: dict[str, list[FakeRecord]] = {
            model_manager.settings.COURSE_COLLECTION_NAME: [
                FakeRecord(
                    id="seed-1",
                    payload={
                        "course_id": "cs101",
                        "document_id": "doc1",
                        "filename": "Lecture1.pdf",
                        "page_number": 5,
                        "chunk_index": 0,
                        "text": "Gradient descent iteratively updates model weights opposite to the loss gradient.",
                    },
                ),
                FakeRecord(
                    id="seed-2",
                    payload={
                        "course_id": "cs101",
                        "document_id": "doc1",
                        "filename": "Lecture1.pdf",
                        "page_number": 5,
                        "chunk_index": 1,
                        "text": "The learning rate controls the magnitude of each parameter update step.",
                    },
                ),
            ]
        }
        self._error: Exception | None = None
        self.upserted_points: list[Any] = []

    def clear(self) -> None:
        self._collections.clear()

    def set_error(self, exc: Exception | None) -> None:
        self._error = exc

    def _raise_if_error(self) -> None:
        if self._error is not None:
            raise self._error

    @staticmethod
    def _matches_filter(payload: dict[str, Any], query_filter: Any) -> bool:
        if query_filter is None:
            return True
        for cond in getattr(query_filter, "must", None) or []:
            key = getattr(cond, "key", None)
            match_obj = getattr(cond, "match", None)
            expected = getattr(match_obj, "value", None)
            if key is not None and payload.get(key) != expected:
                return False
        for cond in getattr(query_filter, "must_not", None) or []:
            key = getattr(cond, "key", None)
            match_obj = getattr(cond, "match", None)
            excluded = getattr(match_obj, "value", None)
            if key is not None and payload.get(key) == excluded:
                return False
        return True

    def collection_exists(self, collection_name: str, **_kwargs: Any) -> bool:
        self._raise_if_error()
        return collection_name in self._collections

    def create_collection(self, collection_name: str, **_kwargs: Any) -> bool:
        self._raise_if_error()
        self._collections.setdefault(collection_name, [])
        return True

    def upsert(
        self,
        collection_name: str,
        points: Sequence[Any],
        **_kwargs: Any,
    ) -> dict[str, str]:
        self._raise_if_error()
        bucket = self._collections.setdefault(collection_name, [])
        for point in points:
            self.upserted_points.append(point)
            point_id = str(getattr(point, "id", ""))
            raw_vector = getattr(point, "vector", None)
            vector = (
                [float(v) for v in raw_vector]
                if isinstance(raw_vector, Sequence) and not isinstance(raw_vector, (str, bytes))
                else None
            )
            record = FakeRecord(
                id=point_id,
                payload=dict(getattr(point, "payload", {}) or {}),
                vector=vector,
            )
            existing_index = next(
                (idx for idx, item in enumerate(bucket) if item.id == point_id),
                None,
            )
            if existing_index is not None:
                bucket[existing_index] = record
            else:
                bucket.append(record)
        return {"status": "completed"}

    def retrieve(
        self, collection_name: str, ids: Sequence[str], **_kwargs: Any
    ) -> list[FakeRecord]:
        self._raise_if_error()
        return [record for record in self._collections.get(collection_name, []) if record.id in ids]

    def delete(
        self,
        collection_name: str,
        points_selector: Any,
        **_kwargs: Any,
    ) -> dict[str, str]:
        self._raise_if_error()
        records = self._collections.get(collection_name, [])
        if isinstance(points_selector, list):
            self._collections[collection_name] = [rec for rec in records if rec.id not in points_selector]
        else:
            self._collections[collection_name] = [
                rec for rec in records if not self._matches_filter(rec.payload, points_selector)
            ]
        return {"status": "completed"}

    def scroll(
        self,
        collection_name: str,
        scroll_filter: Any = None,
        limit: int = 10,
        offset: int | None = None,
        **_kwargs: Any,
    ) -> tuple[list[FakeRecord], int | None]:
        self._raise_if_error()
        records = [
            rec
            for rec in self._collections.get(collection_name, [])
            if self._matches_filter(rec.payload, scroll_filter)
        ]
        start = int(offset or 0)
        batch = records[start : start + limit]
        next_offset = start + limit if start + limit < len(records) else None
        return batch, next_offset

    @staticmethod
    def _cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
        dot = sum(float(a) * float(b) for a, b in zip(vec_a, vec_b, strict=True))
        norm_a = math.sqrt(sum(float(a) * float(a) for a in vec_a))
        norm_b = math.sqrt(sum(float(b) * float(b) for b in vec_b))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return dot / (norm_a * norm_b)

    def query_points(
        self,
        collection_name: str,
        query: Any = None,
        query_filter: Any = None,
        limit: int = 10,
        score_threshold: float | None = None,
        **_kwargs: Any,
    ) -> FakeQueryResponse:
        self._raise_if_error()
        records = [
            rec
            for rec in self._collections.get(collection_name, [])
            if self._matches_filter(rec.payload, query_filter)
        ]
        if (
            isinstance(query, Sequence)
            and not isinstance(query, (str, bytes))
            and any(rec.vector is not None and len(rec.vector) == len(query) for rec in records)
        ):
            scored: list[FakeRecord] = []
            for rec in records:
                if rec.vector is None or len(rec.vector) != len(query):
                    continue
                similarity = self._cosine_similarity(query, rec.vector)
                if score_threshold is not None and similarity < score_threshold:
                    continue
                scored.append(
                    FakeRecord(
                        id=rec.id,
                        payload=dict(rec.payload),
                        vector=list(rec.vector),
                        score=similarity,
                    )
                )
            scored.sort(key=lambda item: (-item.score, item.id))
            return FakeQueryResponse(points=scored[:limit])
        return FakeQueryResponse(points=records[:limit])


class MockLLM:
    def __init__(self) -> None:
        self._response_text: str = "{}"
        self._error: Exception | None = None
        self.calls: list[dict[str, Any]] = []

    def set_json(self, payload: dict[str, Any]) -> None:
        self._error = None
        self._response_text = json.dumps(payload)

    def set_raw(self, raw_text: str) -> None:
        self._error = None
        self._response_text = raw_text

    def set_error(self, exc: Exception) -> None:
        self._error = exc

    def generate(
        self,
        messages: Sequence[dict[str, str]],
        **kwargs: Any,
    ) -> str:
        self.calls.append({"messages": list(messages), "kwargs": kwargs})
        if self._error is not None:
            raise self._error
        return self._response_text

    async def agenerate(
        self,
        messages: Sequence[dict[str, str]],
        **kwargs: Any,
    ) -> str:
        return self.generate(messages, **kwargs)

    async def astream(
        self,
        messages: Sequence[dict[str, str]],
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        self.calls.append({"messages": list(messages), "kwargs": kwargs})
        if self._error is not None:
            raise self._error
        for part in self._response_text.split(" "):
            if part:
                yield f"{part} "


class MockEmbeddings:
    def __init__(self) -> None:
        self._vector: list[float] = [0.1, 0.2, 0.3, 0.4]
        self._vector_fn: Callable[[str], list[float]] | None = None
        self._error: Exception | None = None
        self.aembed_calls: list[str] = []
        self.cpu_only_calls: list[bool] = []
        self.embed_many_calls: list[list[str]] = []

    def set_error(self, exc: Exception | None) -> None:
        self._error = exc

    def set_vector_fn(self, fn: Callable[[str], list[float]] | None) -> None:
        self._vector_fn = fn

    def _compute(self, text: str) -> list[float]:
        if self._vector_fn is not None:
            return list(self._vector_fn(text))
        return list(self._vector)

    async def aembed(
        self, text: str, *, cpu_only: bool = False, allow_fallback: bool = True
    ) -> list[float]:
        self.aembed_calls.append(text)
        self.cpu_only_calls.append(cpu_only)
        if self._error is not None:
            raise self._error
        return self._compute(text)

    def embed_many(self, texts: Sequence[str]) -> list[list[float]]:
        items = list(texts)
        self.embed_many_calls.append(items)
        if self._error is not None:
            raise self._error
        return [self._compute(item) for item in items]


@pytest.fixture
def fake_qdrant(monkeypatch: pytest.MonkeyPatch) -> FakeQdrantClient:
    qdrant = FakeQdrantClient()
    monkeypatch.setattr(model_manager, "get_qdrant_client", lambda: qdrant)
    return qdrant


@pytest.fixture
def mock_llm(monkeypatch: pytest.MonkeyPatch) -> MockLLM:
    stub = MockLLM()
    monkeypatch.setattr(llm, "generate", stub.generate)
    monkeypatch.setattr(llm, "agenerate", stub.agenerate)
    monkeypatch.setattr(llm, "astream", stub.astream)
    return stub


@pytest.fixture
def mock_embeddings(monkeypatch: pytest.MonkeyPatch) -> MockEmbeddings:
    stub = MockEmbeddings()
    monkeypatch.setattr(embeddings, "aembed", stub.aembed)
    monkeypatch.setattr(embeddings, "embed_many", stub.embed_many)
    return stub


@pytest.fixture
def client(
    monkeypatch: pytest.MonkeyPatch,
    fake_qdrant: FakeQdrantClient,
    mock_llm: MockLLM,
    mock_embeddings: MockEmbeddings,
) -> Iterator[TestClient]:
    async def _noop() -> None:
        return None

    monkeypatch.setattr(model_manager, "startup", _noop)
    monkeypatch.setattr(model_manager, "shutdown", _noop)

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def valid_summary_payload() -> dict[str, Any]:
    return {
        "title": "Gradient Descent Overview",
        "overview": "Gradient descent minimizes loss by moving opposite to the gradient.",
        "key_concepts": [
            {
                "concept": "Learning Rate",
                "explanation": "Scales the magnitude of each weight update.",
            }
        ],
        "definitions": [
            {
                "term": "Gradient",
                "definition": "Vector of partial derivatives of the loss function.",
            }
        ],
        "takeaways": ["Step opposite to the gradient to reduce loss."],
        "real_world_examples": [
            "Walking downhill in dense fog by feeling the steepest downward slope.",
            "Adjusting a thermostat in small steps toward a target temperature.",
        ],
        "self_check_questions": [
            "Which direction relative to the gradient does gradient descent move?",
            "What role does the learning rate play during updates?",
            "What happens if the learning rate is set too high?",
        ],
    }


@pytest.fixture
def valid_quiz_payload() -> dict[str, Any]:
    return {
        "title": "Optimization Quiz",
        "questions": [
            {
                "question": "What does the learning rate control in gradient descent?",
                "question_type": "multiple_choice",
                "options": [
                    "Step magnitude",
                    "Dataset size",
                    "Number of layers",
                    "Vocabulary length",
                ],
                "correct_answer": "Step magnitude",
                "explanation": "The learning rate scales the size of each parameter update.",
                "difficulty": "medium",
            },
            {
                "question": "Which direction does gradient descent update weights?",
                "question_type": "multiple_choice",
                "options": [
                    "Opposite to the loss gradient",
                    "Along the positive gradient",
                    "In a random direction",
                    "Orthogonal to all axes",
                ],
                "correct_answer": "Opposite to the loss gradient",
                "explanation": "Moving opposite to the gradient decreases the loss function.",
                "difficulty": "medium",
            },
        ],
    }


@pytest.fixture
def valid_flashcards_payload() -> dict[str, Any]:
    return {
        "title": "Gradient Descent Flashcards",
        "cards": [
            {
                "front": "What does gradient descent update weights relative to?",
                "back": "Opposite to the gradient of the loss function.",
                "hint": "Think about moving downhill.",
                "difficulty": "easy",
                "category": "Concept",
                "source_reference": "Lecture1.pdf (p. 5)",
                "tags": ["optimization", "gradient-descent"],
            }
        ],
    }


@pytest.fixture
def valid_explain_card_payload() -> dict[str, Any]:
    return {
        "explanation": "Negating the gradient ensures each parameter update moves toward lower loss.",
        "example": "If the slope at weight w is +2 and learning rate is 0.1, w decreases by 0.2.",
    }


@pytest.fixture
def valid_mindmap_payload() -> dict[str, Any]:
    return {
        "root_id": "n1",
        "title": "Gradient Descent",
        "nodes": [
            {"id": "n1", "label": "Gradient Descent", "level": 0, "summary": "Optimization algorithm"},
            {"id": "n2", "label": "Learning Rate", "level": 1, "summary": "Controls step size"},
        ],
        "edges": [
            {"source": "n1", "target": "n2", "relation": "configured by"},
            {"source": "n1", "target": "n1", "relation": "invalid self loop"},
            {"source": "n1", "target": "n999", "relation": "invalid dangling edge"},
        ],
    }


@pytest.fixture
def valid_tutor_payload() -> dict[str, Any]:
    return {
        "answer": "Gradient descent updates weights opposite to the loss gradient [Source 1], scaled by the learning rate [Source 2].",
        "key_points": [
            "Moves opposite to the gradient",
            "Learning rate sets update step size",
        ],
        "follow_up_questions": [
            "What happens when the learning rate is too large?",
            "How does stochastic gradient descent differ from batch gradient descent?",
        ],
        "grounded_in_material": True,
    }
