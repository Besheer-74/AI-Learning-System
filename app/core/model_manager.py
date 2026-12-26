import asyncio
import logging
import threading
from contextlib import nullcontext
from functools import lru_cache
from typing import Any

import httpx
import ollama
from pydantic import BaseModel
from qdrant_client import QdrantClient

from app.core import config as app_config
from app.core.config import Settings
from app.core.exceptions import DocumentProcessingError, ModelConnectionError, VectorStoreError

logger = logging.getLogger(__name__)


def _resolve_default_settings() -> Settings:
    getter = getattr(app_config, "get_settings", None)
    if callable(getter):
        return getter()
    return app_config.settings


class ModelManager:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or _resolve_default_settings()
        self._ollama_client: ollama.Client | None = None
        self._async_ollama_client: ollama.AsyncClient | None = None
        self._qdrant_client: QdrantClient | None = None
        self._docling_converter: Any = None
        self._docling_lock = threading.Lock()
        self._qdrant_lock = threading.Lock()
        self._qdrant_io_lock = threading.RLock()

    def local_qdrant_guard(self) -> Any:
        return self._qdrant_io_lock if self.settings.QDRANT_USE_LOCAL_DISK else nullcontext()

    def _cfg(self, name: str, default: Any) -> Any:
        return getattr(self.settings, name, default)

    def _ollama_timeout(self) -> httpx.Timeout:
        read = float(self._cfg("OLLAMA_TIMEOUT", 180.0))
        connect = float(self._cfg("OLLAMA_CONNECT_TIMEOUT", 5.0))
        return httpx.Timeout(connect=connect, read=read, write=30.0, pool=10.0)

    def get_ollama_client(self) -> ollama.Client:
        if self._ollama_client is None:
            try:
                self._ollama_client = ollama.Client(
                    host=self.settings.OLLAMA_BASE_URL,
                    timeout=self._ollama_timeout(),
                )
            except Exception as exc:
                raise ModelConnectionError(f"Failed to create Ollama client: {exc}") from exc
        return self._ollama_client

    def get_async_ollama_client(self) -> ollama.AsyncClient:
        if self._async_ollama_client is None:
            try:
                self._async_ollama_client = ollama.AsyncClient(
                    host=self.settings.OLLAMA_BASE_URL,
                    timeout=self._ollama_timeout(),
                )
            except Exception as exc:
                raise ModelConnectionError(f"Failed to create async Ollama client: {exc}") from exc
        return self._async_ollama_client

    def get_qdrant_client(self) -> QdrantClient:
        if self._qdrant_client is None:
            with self._qdrant_lock:
                if self._qdrant_client is None:
                    try:
                        if self.settings.QDRANT_USE_LOCAL_DISK:
                            logger.warning(
                                "Qdrant local-disk mode is for dev/test only "
                                "(single process, no multi-worker)."
                            )
                            qdrant_path = self._cfg(
                                "QDRANT_PATH",
                                self._cfg("QDRANT_LOCAL_PATH", "./qdrant_db"),
                            )
                            self._qdrant_client = QdrantClient(path=qdrant_path)
                        else:
                            if not self.settings.QDRANT_URL:
                                raise ValueError("QDRANT_URL is empty and local-disk mode is off")
                            self._qdrant_client = QdrantClient(
                                url=self.settings.QDRANT_URL,
                                api_key=self.settings.QDRANT_API_KEY or None,
                                timeout=int(self._cfg("QDRANT_TIMEOUT", 10)),
                            )
                    except Exception as exc:
                        raise VectorStoreError(f"Failed to connect to Qdrant: {exc}") from exc
        return self._qdrant_client

    def get_docling_converter(self) -> Any:
        if self._docling_converter is None:
            with self._docling_lock:
                if self._docling_converter is None:
                    try:
                        from docling.datamodel.base_models import InputFormat
                        from docling.datamodel.pipeline_options import PdfPipelineOptions
                        from docling.document_converter import (
                            DocumentConverter,
                            PdfFormatOption,
                        )

                        pdf_options = PdfPipelineOptions(do_ocr=self.settings.DOCLING_DO_OCR)
                        self._docling_converter = DocumentConverter(
                            format_options={
                                InputFormat.PDF: PdfFormatOption(pipeline_options=pdf_options)
                            }
                        )
                    except Exception as exc:
                        raise DocumentProcessingError(
                            f"Failed to initialize Docling converter: {exc}"
                        ) from exc
        return self._docling_converter

    def get_default_llm_options(
        self,
        temperature: float | None = None,
        num_ctx: int | None = None,
        num_predict: int | None = None,
        **extra_options: Any,
    ) -> dict[str, Any]:
        options: dict[str, Any] = {
            "temperature": temperature if temperature is not None else self.settings.LLM_TEMPERATURE,
            "num_ctx": num_ctx if num_ctx is not None else self.settings.LLM_NUM_CTX,
            "num_predict": num_predict if num_predict is not None else int(self._cfg("LLM_NUM_PREDICT", 2048)),
        }
        for key, value in extra_options.items():
            if value is not None:
                options[key] = value
        return options

    def get_chat_kwargs(
        self,
        *,
        model: str | None = None,
        json_schema: type[BaseModel] | dict[str, Any] | None = None,
        json_mode: bool = False,
        think: bool | None = None,
        temperature: float | None = None,
        num_ctx: int | None = None,
        num_predict: int | None = None,
        **extra_options: Any,
    ) -> dict[str, Any]:
        default_think = bool(
            self._cfg("LLM_THINK", self._cfg("ENABLE_THINKING_DEFAULT", False))
        )
        selected_model = (model or "").strip() or self.settings.LLM_MODEL
        kwargs: dict[str, Any] = {
            "model": selected_model,
            "options": self.get_default_llm_options(
                temperature=temperature,
                num_ctx=num_ctx,
                num_predict=num_predict,
                **extra_options,
            ),
            "keep_alive": self._cfg("LLM_KEEP_ALIVE", "30m"),
            "think": default_think if think is None else think,
        }
        if json_schema is not None:
            if isinstance(json_schema, type) and issubclass(json_schema, BaseModel):
                kwargs["format"] = json_schema.model_json_schema()
            else:
                kwargs["format"] = json_schema
        elif json_mode:
            kwargs["format"] = "json"
        return kwargs

    @staticmethod
    def _extract_model_names(response: Any) -> list[str]:
        models = getattr(response, "models", None)
        if models is None and isinstance(response, dict):
            models = response.get("models", [])

        names: list[str] = []
        for item in models or []:
            name = getattr(item, "model", None) or (
                item.get("model") or item.get("name") if isinstance(item, dict) else None
            )
            if name:
                names.append(str(name))
        return names

    @staticmethod
    def _is_model_installed(target: str, installed_list: list[str]) -> bool:
        target_norm = target if ":" in target else f"{target}:latest"
        installed_norm = {m if ":" in m else f"{m}:latest" for m in installed_list}
        return target in installed_list or target_norm in installed_norm

    async def _check_ollama(self) -> dict[str, Any]:
        timeout = float(self._cfg("HEALTH_CHECK_TIMEOUT", 3.0))
        try:
            client = self.get_async_ollama_client()
            response = await asyncio.wait_for(client.list(), timeout=timeout)
            installed = self._extract_model_names(response)
            return {
                "connected": True,
                "base_url": self.settings.OLLAMA_BASE_URL,
                "models": {
                    self.settings.LLM_MODEL: self._is_model_installed(
                        self.settings.LLM_MODEL, installed
                    ),
                    self.settings.EMBEDDING_MODEL: self._is_model_installed(
                        self.settings.EMBEDDING_MODEL, installed
                    ),
                },
                "error": None,
            }
        except Exception as exc:
            return {
                "connected": False,
                "base_url": self.settings.OLLAMA_BASE_URL,
                "models": {},
                "error": str(exc) or type(exc).__name__,
            }

    async def _check_qdrant(self) -> dict[str, Any]:
        timeout = float(self._cfg("HEALTH_CHECK_TIMEOUT", 3.0))
        mode = "local" if self.settings.QDRANT_USE_LOCAL_DISK else "remote"
        try:
            client = await asyncio.wait_for(
                asyncio.to_thread(self.get_qdrant_client), timeout=timeout
            )
            await asyncio.wait_for(asyncio.to_thread(client.get_collections), timeout=timeout)
            return {"connected": True, "mode": mode, "error": None}
        except Exception as exc:
            return {"connected": False, "mode": mode, "error": str(exc) or type(exc).__name__}

    async def async_health_status(self) -> dict[str, Any]:
        ollama_status, qdrant_status = await asyncio.gather(
            self._check_ollama(), self._check_qdrant()
        )
        return {"ollama": ollama_status, "qdrant": qdrant_status}

    async def startup(self) -> None:
        self.get_async_ollama_client()

        health = await self.async_health_status()

        ollama_h = health["ollama"]
        if not ollama_h["connected"]:
            logger.error("Ollama is NOT reachable at startup: %s", ollama_h["error"])
        else:
            for model_name, installed in ollama_h["models"].items():
                if not installed:
                    logger.error(
                        "Ollama model '%s' is not installed. Run: ollama pull %s",
                        model_name,
                        model_name,
                    )

        if not health["qdrant"]["connected"]:
            logger.error("Qdrant is NOT reachable at startup: %s", health["qdrant"]["error"])

        if self._cfg("DOCLING_WARMUP", False):
            try:
                await asyncio.to_thread(self.get_docling_converter)
                logger.info("Docling converter warmed up.")
            except Exception as exc:
                logger.error("Docling warm-up failed: %s", exc)

        logger.info("ModelManager startup finished (see errors above if any).")

    @staticmethod
    def _safe_close(name: str, client: Any) -> None:
        try:
            close = getattr(client, "close", None)
            if callable(close):
                close()
            else:
                inner = getattr(client, "_client", None)
                if inner is not None and hasattr(inner, "close"):
                    inner.close()
        except Exception as exc:
            logger.warning("Error while closing %s: %s", name, exc)

    async def shutdown(self) -> None:
        if self._async_ollama_client is not None:
            try:
                inner = getattr(self._async_ollama_client, "_client", None)
                if inner is not None:
                    await inner.aclose()
            except Exception as exc:
                logger.warning("Error while closing async Ollama client: %s", exc)
            self._async_ollama_client = None

        if self._ollama_client is not None:
            self._safe_close("Ollama client", self._ollama_client)
            self._ollama_client = None

        if self._qdrant_client is not None:
            self._safe_close("Qdrant client", self._qdrant_client)
            self._qdrant_client = None

        self._docling_converter = None
        logger.info("ModelManager shut down cleanly.")


@lru_cache(maxsize=1)
def get_model_manager() -> ModelManager:
    return ModelManager()


model_manager = get_model_manager()
