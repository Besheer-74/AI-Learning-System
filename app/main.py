from __future__ import annotations

import hmac
import time
from collections import defaultdict, deque
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response

from app.api.analytics import router as analytics_router
from app.api.community import router as community_router
from app.api.documents import router as documents_router
from app.api.flashcards import router as flashcards_router
from app.api.jobs import router as jobs_router
from app.api.mindmaps import router as mindmaps_router
from app.api.quizzes import router as quizzes_router
from app.api.summaries import router as summaries_router
from app.api.tutor import router as tutor_router
from app.core.config import settings
from app.core.model_manager import model_manager

_PUBLIC_PATHS: frozenset[str] = frozenset(
    {"/", "/health", "/docs", "/openapi.json", "/redoc"}
)
_rate_buckets: dict[str, deque[float]] = defaultdict(deque)


def reset_rate_limiter() -> None:
    _rate_buckets.clear()


def _parse_cors_origins(raw: str) -> list[str]:
    origins = [item.strip() for item in raw.split(",") if item.strip()]
    return origins or ["*"]


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    await model_manager.startup()
    try:
        yield
    finally:
        await model_manager.shutdown()


app = FastAPI(
    title=settings.APP_NAME,
    debug=settings.DEBUG,
    version="0.1.0",
    lifespan=lifespan,
)

_cors_origins = _parse_cors_origins(settings.CORS_ORIGINS)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials="*" not in _cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def security_and_rate_limit(
    request: Request,
    call_next: Callable[[Request], Awaitable[Response]],
) -> Response:
    api_key = str(getattr(model_manager.settings, "SERVICE_API_KEY", "") or "").strip()
    if api_key and request.url.path not in _PUBLIC_PATHS:
        provided = request.headers.get("X-API-Key", "")
        if not hmac.compare_digest(provided, api_key):
            return JSONResponse(
                status_code=401,
                content={"detail": "Invalid or missing API key"},
            )

    max_requests = int(getattr(model_manager.settings, "RATE_LIMIT_REQUESTS", 0) or 0)
    window = max(1, int(getattr(model_manager.settings, "RATE_LIMIT_WINDOW_SECONDS", 60) or 60))
    if max_requests > 0 and request.url.path != "/health":
        client_host = request.client.host if request.client else "unknown"
        now = time.monotonic()
        bucket = _rate_buckets[client_host]
        cutoff = now - window
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        if len(bucket) >= max_requests:
            return JSONResponse(
                status_code=429,
                content={"detail": "Rate limit exceeded"},
                headers={"Retry-After": str(window)},
            )
        bucket.append(now)

    return await call_next(request)


app.include_router(analytics_router)
app.include_router(community_router)
app.include_router(summaries_router)
app.include_router(quizzes_router)
app.include_router(flashcards_router)
app.include_router(jobs_router)
app.include_router(mindmaps_router)
app.include_router(tutor_router)
app.include_router(documents_router)


@app.get("/")
def root() -> dict[str, str]:
    return {
        "service": settings.APP_NAME,
        "status": "running",
        "llm_model": settings.LLM_MODEL,
        "embedding_model": settings.EMBEDDING_MODEL,
    }


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/health/details")
async def health_details() -> dict[str, object]:
    dependencies = await model_manager.async_health_status()
    all_ready = bool(
        dependencies["ollama"]["connected"] and dependencies["qdrant"]["connected"]
    )
    return {
        "status": "ok" if all_ready else "degraded",
        "dependencies": dependencies,
    }
