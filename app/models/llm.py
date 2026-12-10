"""Ollama chat model helpers used by AI workflows."""

from collections.abc import AsyncIterator, Iterator, Sequence
from typing import Any

from pydantic import BaseModel

from app.core.exceptions import ModelConnectionError
from app.core.model_manager import ModelManager, model_manager


class LLM:
    """Small sync/async interface for the configured Ollama chat model."""

    def __init__(self, manager: ModelManager | None = None) -> None:
        self.manager = manager or model_manager

    @staticmethod
    def _content(response: Any) -> str:
        message = getattr(response, "message", None)
        content = getattr(message, "content", None)
        if content is None and isinstance(response, dict):
            content = response.get("message", {}).get("content", "")
        return content or ""

    def generate(
        self,
        messages: Sequence[dict[str, str]],
        *,
        json_schema: type[BaseModel] | dict[str, Any] | None = None,
        json_mode: bool = False,
        think: bool | None = None,
        temperature: float | None = None,
        num_ctx: int | None = None,
        num_predict: int | None = None,
        **options: Any,
    ) -> str:
        """Generate one complete answer from chat messages."""
        kwargs = self.manager.get_chat_kwargs(
            json_schema=json_schema,
            json_mode=json_mode,
            think=think,
            temperature=temperature,
            num_ctx=num_ctx,
            num_predict=num_predict,
            **options,
        )
        try:
            response = self.manager.get_ollama_client().chat(
                messages=list(messages), **kwargs
            )
            return self._content(response)
        except Exception as exc:
            raise ModelConnectionError(f"Ollama chat request failed: {exc}") from exc

    async def agenerate(
        self,
        messages: Sequence[dict[str, str]],
        *,
        json_schema: type[BaseModel] | dict[str, Any] | None = None,
        json_mode: bool = False,
        think: bool | None = None,
        temperature: float | None = None,
        num_ctx: int | None = None,
        num_predict: int | None = None,
        **options: Any,
    ) -> str:
        """Async equivalent of :meth:`generate`."""
        kwargs = self.manager.get_chat_kwargs(
            json_schema=json_schema,
            json_mode=json_mode,
            think=think,
            temperature=temperature,
            num_ctx=num_ctx,
            num_predict=num_predict,
            **options,
        )
        try:
            response = await self.manager.get_async_ollama_client().chat(
                messages=list(messages), **kwargs
            )
            return self._content(response)
        except Exception as exc:
            raise ModelConnectionError(f"Ollama chat request failed: {exc}") from exc

    def stream(
        self, messages: Sequence[dict[str, str]], **kwargs: Any
    ) -> Iterator[str]:
        """Yield generated text as Ollama returns it."""
        chat_kwargs = self.manager.get_chat_kwargs(**kwargs)
        try:
            for chunk in self.manager.get_ollama_client().chat(
                messages=list(messages), stream=True, **chat_kwargs
            ):
                content = self._content(chunk)
                if content:
                    yield content
        except Exception as exc:
            raise ModelConnectionError(f"Ollama streaming request failed: {exc}") from exc

    async def astream(
        self, messages: Sequence[dict[str, str]], **kwargs: Any
    ) -> AsyncIterator[str]:
        """Async streaming counterpart to :meth:`stream`."""
        chat_kwargs = self.manager.get_chat_kwargs(**kwargs)
        try:
            stream = await self.manager.get_async_ollama_client().chat(
                messages=list(messages), stream=True, **chat_kwargs
            )
            async for chunk in stream:
                content = self._content(chunk)
                if content:
                    yield content
        except Exception as exc:
            raise ModelConnectionError(f"Ollama streaming request failed: {exc}") from exc


llm = LLM()


__all__ = ["LLM", "llm"]
