from __future__ import annotations

import asyncio
import math
import re
import threading
from collections import Counter
from typing import Any

from app.core.model_manager import ModelManager, model_manager

_TOKEN_RE = re.compile(r"[\w\u0600-\u06FF]+", re.UNICODE)


def _extract_text(payload: dict[str, Any]) -> str:
    raw = (
        payload.get("text")
        or payload.get("content")
        or payload.get("page_content")
        or ""
    )
    return str(raw).strip()


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def hybrid_rrf_rerank(
    query: str,
    payloads: list[dict[str, Any]],
    *,
    k: int = 60,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[dict[str, Any]]:
    if len(payloads) < 2:
        return list(payloads)
    query_tokens = _tokenize(query)
    if not query_tokens:
        return list(payloads)

    doc_tokens_list = [_tokenize(_extract_text(payload)) for payload in payloads]
    doc_count = len(doc_tokens_list)
    avgdl = sum(len(tokens) for tokens in doc_tokens_list) / max(doc_count, 1)
    if avgdl == 0:
        return list(payloads)

    doc_freqs: Counter[str] = Counter()
    for tokens in doc_tokens_list:
        for term in set(tokens):
            doc_freqs[term] += 1

    bm25_scores: list[tuple[int, float]] = []
    for idx, tokens in enumerate(doc_tokens_list):
        term_counts = Counter(tokens)
        doc_len = len(tokens)
        score = 0.0
        for term in query_tokens:
            tf = term_counts.get(term, 0)
            if tf == 0:
                continue
            df = doc_freqs.get(term, 0)
            idf = math.log(1.0 + (doc_count - df + 0.5) / (df + 0.5))
            denom = tf + k1 * (1.0 - b + b * (doc_len / avgdl))
            score += idf * (tf * (k1 + 1.0)) / denom
        bm25_scores.append((idx, score))

    bm25_scores.sort(key=lambda item: (-item[1], item[0]))
    bm25_ranks = {idx: rank for rank, (idx, _) in enumerate(bm25_scores, start=1)}

    fused: list[tuple[float, int, dict[str, Any]]] = []
    for dense_idx, payload in enumerate(payloads):
        dense_rank = dense_idx + 1
        bm25_rank = bm25_ranks[dense_idx]
        rrf_score = (1.0 / (k + dense_rank)) + (1.0 / (k + bm25_rank))
        fused.append((rrf_score, dense_idx, payload))

    fused.sort(key=lambda item: (-item[0], item[1]))
    return [item[2] for item in fused]


class CrossEncoderReranker:
    def __init__(self, manager: ModelManager | None = None) -> None:
        self.manager = manager or model_manager
        self._lock = threading.Lock()
        self._model: Any = None
        self._loaded_model_name: str | None = None

    def _model_name(self) -> str:
        return str(getattr(self.manager.settings, "RERANK_MODEL", "") or "").strip()

    def _configured_enabled(self) -> bool:
        return bool(getattr(self.manager.settings, "RERANK_ENABLED", False)) and bool(
            self._model_name()
        )

    def _load_model(self) -> Any:
        name = self._model_name()
        if not name:
            return None
        if self._model is not None and self._loaded_model_name == name:
            return self._model
        with self._lock:
            if self._model is None or self._loaded_model_name != name:
                try:
                    from sentence_transformers import CrossEncoder

                    self._model = CrossEncoder(name)
                    self._loaded_model_name = name
                except Exception:
                    return None
        return self._model

    def is_enabled(self) -> bool:
        return self._configured_enabled() and self._load_model() is not None

    def rerank(
        self,
        query: str,
        payloads: list[dict[str, Any]],
        top_k: int = 5,
    ) -> tuple[list[dict[str, Any]], bool]:
        if not payloads:
            return [], False
        model = self._load_model()
        if model is None:
            return payloads[:top_k], False

        pairs = [(query, _extract_text(payload)) for payload in payloads]
        try:
            scores = model.predict(pairs)
            enriched: list[dict[str, Any]] = []
            for payload, score in zip(payloads, scores, strict=True):
                item = dict(payload)
                item["rerank_score"] = float(score)
                enriched.append(item)
            enriched.sort(key=lambda item: float(item.get("rerank_score", 0.0)), reverse=True)
            return enriched[:top_k], True
        except Exception:
            return payloads[:top_k], False

    async def arerank(
        self,
        query: str,
        payloads: list[dict[str, Any]],
        top_k: int = 5,
    ) -> tuple[list[dict[str, Any]], bool]:
        return await asyncio.to_thread(self.rerank, query, payloads, top_k)


reranker = CrossEncoderReranker()

__all__ = ["CrossEncoderReranker", "hybrid_rrf_rerank", "reranker"]
