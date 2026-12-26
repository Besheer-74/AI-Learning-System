from __future__ import annotations

import asyncio
import json
import math
import re
from http import HTTPStatus
from time import monotonic
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

from app.core.exceptions import AIServiceError, ModelOutputError, VectorStoreError
from app.core.model_manager import model_manager
from app.models.embeddings import embeddings
from app.schemas.community import (
    CommunityQuestionDeleteResponse,
    CommunityQuestionIndexRequest,
    CommunityQuestionIndexResponse,
    DuplicateQuestionsRequest,
    DuplicateQuestionsResponse,
    SimilarQuestion,
)


_CPU_RETRY_SECONDS = 300
_cpu_until = 0.0
_GD_CONTEXT = re.compile(r"\b(?:weights?|gradients?|learning rate|loss function|optimizer)\b", re.I)
_GRADIENT_DESCENT = re.compile(r"\b(?:\u0627\u0644\u0646\u0632\u0648\u0644|\u0627\u0644\u0627\u0646\u062d\u062f\u0627\u0631) \u0627\u0644\u062a\u062f\u0631\u064a\u062c\u064a\b")
_OPPOSITE_TERMS = (
    ("ascending", "descending"),
    ("minimum", "maximum"),
    ("smallest", "largest"),
    ("upload", "download"),
    ("area", "perimeter"),
    ("time complexity", "space complexity"),
    ("\u0645\u0633\u0627\u062d\u0629", "\u0645\u062d\u064a\u0637"),
    ("\u0623\u0631\u0641\u0639", "\u0623\u062d\u0645\u0644"),
)
_TERM_PATTERNS = tuple(
    (re.compile(rf"\b{left}\b"), re.compile(rf"\b{right}\b"))
    for left, right in _OPPOSITE_TERMS
)
_CONVERSION = re.compile(
    r"\b(?:convert|cast|transform|\u0623\u062d\u0648\u0644|\u062a\u062d\u0648\u064a\u0644)\s+(?:an? |the )?(\w+) "
    r"(?:to|into|\u0625\u0644\u0649) (?:an? |the )?(\w+)\b"
)


def _different_operations(first: str, second: str) -> bool:
    first, second = first.casefold(), second.casefold()
    for left, right in _TERM_PATTERNS:
        if left.search(first) and not right.search(first):
            if right.search(second) and not left.search(second):
                return True
        elif right.search(first) and not left.search(first):
            if left.search(second) and not right.search(second):
                return True
    a, b = _CONVERSION.search(first), _CONVERSION.search(second)
    if not a or not b:
        return False
    src, dst = (word.removeprefix("\u0627\u0644") for word in a.groups())
    other_src, other_dst = (word.removeprefix("\u0627\u0644") for word in b.groups())
    return src != dst and (src, dst) == (other_dst, other_src)


def _local_guard():
    return model_manager.local_qdrant_guard()


async def _embed_question(text: str) -> list[float]:
    global _cpu_until
    use_cpu = monotonic() < _cpu_until
    for cpu_only in ((True,) if use_cpu else (False, True)):
        try:
            vector = await embeddings.aembed(text, cpu_only=cpu_only, allow_fallback=False)
        except ModelOutputError:
            if cpu_only:
                raise
            continue

        expected_dim = model_manager.settings.EMBEDDING_EXPECTED_DIM
        if (
            vector and (not expected_dim or len(vector) == expected_dim)
            and all(math.isfinite(x) for x in vector) and any(vector)
        ):
            if cpu_only and not use_cpu:
                _cpu_until = monotonic() + _CPU_RETRY_SECONDS
            return vector
    raise ModelOutputError("Ollama returned an invalid question embedding")


def format_question_for_embedding(question: str, body: str | None = None) -> str:
    clean_question = _GRADIENT_DESCENT.sub("gradient descent", question.strip())
    if _GD_CONTEXT.search(clean_question):
        clean_question = re.sub(r"\bGD\b", "gradient descent", clean_question)
    clean_body = (body or "").strip()
    if clean_body:
        return f"{clean_question}\n\n{clean_body}"
    return clean_question


def _legacy_id(course_id: str, question_id: str) -> str:
    return str(uuid5(NAMESPACE_URL, f"community/{course_id}/{question_id}"))


def _point_id(course_id: str, question_id: str) -> str:
    if "/" not in course_id and "/" not in question_id:
        return _legacy_id(course_id, question_id)
    key = json.dumps([course_id, question_id], separators=(",", ":"))
    return str(uuid5(NAMESPACE_URL, f"community-v2/{key}"))


def _existing_ids(
    client: QdrantClient, name: str, course_id: str, question_id: str
) -> list[str]:
    ids = {_point_id(course_id, question_id), _legacy_id(course_id, question_id)}
    records = client.retrieve(
        collection_name=name, ids=list(ids),
        with_payload=["course_id", "question_id"], with_vectors=False,
    )
    return [
        str(record.id) for record in records
        if record.payload and record.payload.get("course_id") == course_id
        and record.payload.get("question_id") == question_id
    ]


def _collection_exists() -> bool:
    try:
        client = model_manager.get_qdrant_client()
        with _local_guard():
            return client.collection_exists(model_manager.settings.COMMUNITY_COLLECTION_NAME)
    except AIServiceError:
        raise
    except Exception as exc:
        raise VectorStoreError("Failed to check the community question index") from exc


def _ensure_collection(client: QdrantClient, name: str, size: int) -> None:
    if client.collection_exists(name):
        return
    try:
        client.create_collection(
            collection_name=name,
            vectors_config=VectorParams(size=size, distance=Distance.COSINE),
        )
    except UnexpectedResponse as exc:
        if exc.status_code != HTTPStatus.CONFLICT or not client.collection_exists(name):
            raise
    except ValueError:
        if not client.collection_exists(name):
            raise


def _build_community_filter(
    course_id: str,
    topic: str | None = None,
    exclude_question_id: str | None = None,
) -> Filter:
    must: list[FieldCondition] = [
        FieldCondition(key="course_id", match=MatchValue(value=course_id)),
    ]
    if topic is not None:
        must.append(FieldCondition(key="topic", match=MatchValue(value=topic)))

    must_not: list[FieldCondition] = []
    if exclude_question_id is not None:
        must_not.append(
            FieldCondition(key="question_id", match=MatchValue(value=exclude_question_id))
        )
    return Filter(must=must, must_not=must_not or None)


def _upsert_question_sync(
    request: CommunityQuestionIndexRequest,
    vector: list[float],
) -> None:
    client = model_manager.get_qdrant_client()
    name = model_manager.settings.COMMUNITY_COLLECTION_NAME
    point_id = _point_id(request.course_id, request.question_id)
    try:
        with _local_guard():
            _ensure_collection(client, name, len(vector))
            previous = []
            if "/" in request.course_id or "/" in request.question_id:
                previous = _existing_ids(client, name, request.course_id, request.question_id)

            client.upsert(
                collection_name=name,
                points=[PointStruct(id=point_id, vector=vector, payload=request.model_dump())],
                wait=True,
            )
            obsolete = [old_id for old_id in previous if old_id != point_id]
            if obsolete:
                client.delete(collection_name=name, points_selector=obsolete, wait=True)
    except AIServiceError:
        raise
    except Exception as exc:
        raise VectorStoreError("Failed to index the community question") from exc


def _search_similar_sync(
    request: DuplicateQuestionsRequest,
    vector: list[float],
    threshold: float,
) -> list[SimilarQuestion]:
    client = model_manager.get_qdrant_client()
    name = model_manager.settings.COMMUNITY_COLLECTION_NAME
    try:
        with _local_guard():
            response = client.query_points(
                collection_name=name,
                query=vector,
                query_filter=_build_community_filter(
                    request.course_id, request.topic, request.exclude_question_id,
                ),
                limit=max(10, request.top_k * 2),
                score_threshold=max(0.0, threshold - 1e-6) if threshold else None,
                with_payload=True,
                with_vectors=False,
            )

        results: list[SimilarQuestion] = []
        for point in response.points:
            payload = point.payload
            if not payload or payload.get("course_id") != request.course_id:
                continue
            if not payload.get("question_id") or not payload.get("question"):
                continue
            score = float(point.score)
            if not math.isfinite(score) or score < 0.0:
                continue
            if math.isclose(score, 1.0, abs_tol=1e-7):
                score = 1.0
            score = min(1.0, score)
            if score < threshold or _different_operations(request.question, payload["question"]):
                continue

            results.append(
                SimilarQuestion(
                    question_id=payload["question_id"],
                    course_id=request.course_id,
                    question=payload["question"],
                    body=payload.get("body"),
                    topic=payload.get("topic"),
                    similarity_score=round(score, 4),
                    similarity_percent=round(score * 100.0, 2),
                    is_duplicate=True,
                )
            )

            if len(results) == request.top_k:
                break
        return results
    except AIServiceError:
        raise
    except Exception as exc:
        raise VectorStoreError("Failed to search the community question index") from exc


def _delete_question_sync(course_id: str, question_id: str) -> bool:
    client = model_manager.get_qdrant_client()
    name = model_manager.settings.COMMUNITY_COLLECTION_NAME
    try:
        with _local_guard():
            if not client.collection_exists(name):
                return False
            ids = _existing_ids(client, name, course_id, question_id)
            if not ids:
                return False
            client.delete(collection_name=name, points_selector=ids, wait=True)
            return True
    except AIServiceError:
        raise
    except Exception as exc:
        raise VectorStoreError("Failed to delete the community question") from exc


async def index_community_question(
    request: CommunityQuestionIndexRequest,
) -> CommunityQuestionIndexResponse:
    text = format_question_for_embedding(request.question, request.body)
    vector = await _embed_question(text)

    await asyncio.to_thread(_upsert_question_sync, request, vector)
    return CommunityQuestionIndexResponse(
        course_id=request.course_id,
        question_id=request.question_id,
        indexed=True,
    )


async def detect_duplicate_questions(
    request: DuplicateQuestionsRequest,
) -> DuplicateQuestionsResponse:
    threshold = (
        request.similarity_threshold
        if request.similarity_threshold is not None
        else float(model_manager.settings.DUPLICATE_SIMILARITY_THRESHOLD)
    )
    matches = []
    if await asyncio.to_thread(_collection_exists):
        text = format_question_for_embedding(request.question, request.body)
        vector = await _embed_question(text)
        matches = await asyncio.to_thread(_search_similar_sync, request, vector, threshold)
    return DuplicateQuestionsResponse(
        course_id=request.course_id,
        is_duplicate=bool(matches),
        threshold_used=threshold,
        total_matches=len(matches),
        similar_questions=matches,
    )


async def delete_community_question(
    course_id: str,
    question_id: str,
) -> CommunityQuestionDeleteResponse:
    clean_course_id = course_id.strip()
    clean_question_id = question_id.strip()
    if not clean_course_id or not clean_question_id:
        raise AIServiceError(
            "course_id and question_id must not be blank",
            status_code=HTTPStatus.UNPROCESSABLE_ENTITY,
        )

    deleted = await asyncio.to_thread(_delete_question_sync, clean_course_id, clean_question_id)
    return CommunityQuestionDeleteResponse(
        course_id=clean_course_id,
        question_id=clean_question_id,
        deleted=deleted,
    )
