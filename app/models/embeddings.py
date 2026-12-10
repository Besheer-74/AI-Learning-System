"""Text embedding helpers for retrieval and similarity workflows."""

from collections.abc import Sequence
from typing import Any

from app.core.exceptions import ModelConnectionError
from app.core.model_manager import ModelManager, model_manager


class Embeddings:
    """Generate vectors using the configured Ollama embedding model."""

    def __init__(self, manager: ModelManager | None = None) -> None:
        self.manager = manager or model_manager

    @staticmethod
    def _vectors(response: Any) -> list[list[float]]:
        vectors = getattr(response, "embeddings", None)
        if vectors is None and isinstance(response, dict):
            vectors = response.get("embeddings")
        if vectors is None:
            raise ValueError("Ollama returned no embeddings")
        return [[float(value) for value in vector] for vector in vectors]

    def embed(self, text: str) -> list[float]:
        """Embed one text string and return its vector."""
        if not text.strip():
            raise ValueError("Text to embed must not be empty")
        try:
            result = self.manager.get_ollama_client().embed(
                model=self.manager.settings.EMBEDDING_MODEL, input=text
            )
            return self._vectors(result)[0]
        except Exception as exc:
            raise ModelConnectionError(f"Ollama embedding request failed: {exc}") from exc

    def embed_many(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed multiple strings in one Ollama request, preserving order."""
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
            if len(vectors) != len(texts):
                raise ValueError("Ollama returned a different number of vectors than inputs")
            return vectors
        except Exception as exc:
            raise ModelConnectionError(f"Ollama embedding request failed: {exc}") from exc

    async def aembed(self, text: str) -> list[float]:
        """Async equivalent of :meth:`embed`."""
        if not text.strip():
            raise ValueError("Text to embed must not be empty")
        try:
            result = await self.manager.get_async_ollama_client().embed(
                model=self.manager.settings.EMBEDDING_MODEL, input=text
            )
            return self._vectors(result)[0]
        except Exception as exc:
            raise ModelConnectionError(f"Ollama embedding request failed: {exc}") from exc

    async def aembed_many(self, texts: Sequence[str]) -> list[list[float]]:
        """Async batch embedding counterpart to :meth:`embed_many`."""
        if not texts:
            return []
        if any(not text.strip() for text in texts):
            raise ValueError("Texts to embed must not contain empty strings")
        try:
            result = await self.manager.get_async_ollama_client().embed(
                model=self.manager.settings.EMBEDDING_MODEL, input=list(texts)
            )
            vectors = self._vectors(result)
            if len(vectors) != len(texts):
                raise ValueError("Ollama returned a different number of vectors than inputs")
            return vectors
        except Exception as exc:
            raise ModelConnectionError(f"Ollama embedding request failed: {exc}") from exc


embeddings = Embeddings()


__all__ = ["Embeddings", "embeddings"]
