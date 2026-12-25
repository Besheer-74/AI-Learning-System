from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.analytics import router as analytics_router
from app.api.documents import router as documents_router
from app.api.flashcards import router as flashcards_router
from app.api.mindmaps import router as mindmaps_router
from app.api.quizzes import router as quizzes_router
from app.api.summaries import router as summaries_router
from app.api.tutor import router as tutor_router
from app.core.config import settings
from app.core.model_manager import model_manager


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

app.include_router(analytics_router)
app.include_router(summaries_router)
app.include_router(quizzes_router)
app.include_router(flashcards_router)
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
