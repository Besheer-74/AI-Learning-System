from __future__ import annotations

import asyncio
import threading
from collections.abc import Sequence
from typing import Any

from app.core.exceptions import ModelConnectionError, ModelOutputError
from app.core.model_manager import ModelManager, model_manager

_ST_MODEL_MAP: dict[str, str] = {
    "nomic-embed-text": "nomic-ai/nomic-embed-text-v1.5",
    "bge-small-en-v1.5": "BAAI/bge-small-en-v1.5",
    "multilingual-e5-small": "intfloat/multilingual-e5-small",
}

_st_lock = threading.Lock()
_st_model: Any = None
_st_model_id: str | None = None


def _get_st_model(model_name: str) -> Any:
    global _st_model, _st_model_id
    model_id = _ST_MODEL_MAP.get(model_name, model_name)
    if _st_model is not None and _st_model_id == model_id:
        return _st_model
    with _st_lock:
        if _st_model is None or _st_model_id != model_id:
            from sentence_transformers import SentenceTransformer

            _st_model = SentenceTransformer(model_id, trust_remote_code=True)
            _st_model_id = model_id
    return _st_model


def _embed_with_st_sync(texts: Sequence[str], model_name: str) -> list[list[float]]:
    model = _get_st_model(model_name)
    vectors = model.encode(list(texts), convert_to_numpy=True, normalize_embeddings=True)
    if getattr(vectors, "ndim", 2) == 1:
        return [[float(v) for v in vectors.tolist()]]
    return [[float(v) for v in row] for row in vectors.tolist()]


class Embeddings:
    def __init__(self, manager: ModelManager | None = None) -> None:
        self.manager = manager or model_manager

    @staticmethod
    def _vectors(response: Any) -> list[list[float]]:
        vectors = getattr(response, "embeddings", None)
        if vectors is None and isinstance(response, dict):
            vectors = response.get("embeddings")
        if not vectors:
            raise ValueError("Ollama returned no embeddings")
        return [[float(value) for value in vector] for vector in vectors]

    def _fallback_model(self) -> str:
        return str(getattr(self.manager.settings, "EMBEDDING_FALLBACK_MODEL", "") or "").strip()

    def _validate_fallback_vectors(self, vectors: list[list[float]], expected_count: int) -> None:
        if len(vectors) != expected_count or any(not vec for vec in vectors):
            raise ValueError("Fallback embedding model returned invalid vectors")
        expected_dim = int(getattr(self.manager.settings, "EMBEDDING_EXPECTED_DIM", 0) or 0)
        if expected_dim > 0 and any(len(vec) != expected_dim for vec in vectors):
            raise ValueError(
                f"Fallback embedding dimension mismatch: expected {expected_dim}"
            )

    def _try_fallback_sync(
        self, texts: Sequence[str], exc: Exception
    ) -> list[list[float]]:
        fallback = self._fallback_model()
        if not fallback:
            raise ModelConnectionError(f"Ollama embedding request failed: {exc}") from exc
        try:
            vectors = _embed_with_st_sync(texts, fallback)
            self._validate_fallback_vectors(vectors, len(texts))
            return vectors
        except Exception as fallback_exc:
            raise ModelConnectionError(
                f"Ollama embedding failed ({exc}); local fallback failed ({fallback_exc})"
            ) from fallback_exc

    async def _try_fallback_async(
        self, texts: Sequence[str], exc: Exception
    ) -> list[list[float]]:
        fallback = self._fallback_model()
        if not fallback:
            raise ModelConnectionError(f"Ollama embedding request failed: {exc}") from exc
        try:
            vectors = await asyncio.to_thread(_embed_with_st_sync, texts, fallback)
            self._validate_fallback_vectors(vectors, len(texts))
            return vectors
        except Exception as fallback_exc:
            raise ModelConnectionError(
                f"Ollama embedding failed ({exc}); local fallback failed ({fallback_exc})"
            ) from fallback_exc

    def embed(self, text: str) -> list[float]:
        if not text.strip():
            raise ValueError("Text to embed must not be empty")
        try:
            result = self.manager.get_ollama_client().embed(
                model=self.manager.settings.EMBEDDING_MODEL, input=text
            )
            vector = self._vectors(result)[0]
            if not vector:
                raise ValueError("Ollama returned an empty embedding vector")
            return vector
        except Exception as exc:
            return self._try_fallback_sync([text], exc)[0]

    def embed_many(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        if any(not text.strip() for text in texts):
            raise ValueError("Texts to embed must not contain empty strings")
        try:
            vectors = self._vectors(
                self.manager.get_ollama_client().embed(
                    model=self.manager.settings.EMBEDDING_MODEL, input=list(texts)
                )
            )
            if len(vectors) != len(texts) or any(not vec for vec in vectors):
                raise ValueError("Ollama returned a different number of vectors than inputs")
            return vectors
        except Exception as exc:
            return self._try_fallback_sync(texts, exc)

    async def aembed(
        self, text: str, *, cpu_only: bool = False, allow_fallback: bool = True
    ) -> list[float]:
        if not text.strip():
            raise ValueError("Text to embed must not be empty")
        try:
            result = await self.manager.get_async_ollama_client().embed(
                model=self.manager.settings.EMBEDDING_MODEL,
                input=text,
                **({"options": {"num_gpu": 0}} if cpu_only else {}),
            )
        except Exception as exc:
            if not allow_fallback:
                raise ModelConnectionError("Ollama embedding request failed") from exc
            return (await self._try_fallback_async([text], exc))[0]
        try:
            vectors = self._vectors(result)
            if len(vectors) != 1 or not vectors[0]:
                raise ValueError("Expected one nonempty embedding")
            return vectors[0]
        except (TypeError, ValueError, OverflowError) as exc:
            if not allow_fallback:
                raise ModelOutputError("Ollama returned a malformed embedding") from exc
            return (await self._try_fallback_async([text], exc))[0]

    async def aembed_many(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        if any(not text.strip() for text in texts):
            raise ValueError("Texts to embed must not contain empty strings")
        try:
            result = await self.manager.get_async_ollama_client().embed(
                model=self.manager.settings.EMBEDDING_MODEL, input=list(texts)
            )
            vectors = self._vectors(result)
            if len(vectors) != len(texts) or any(not vec for vec in vectors):
                raise ValueError("Ollama returned a different number of vectors than inputs")
            return vectors
        except Exception as exc:
            return await self._try_fallback_async(texts, exc)


embeddings = Embeddings()


__all__ = ["Embeddings", "embeddings"]
