from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from typing import TypeVar

from fastapi import HTTPException, status

from app.core.exceptions import AIServiceError

TResponse = TypeVar("TResponse")


async def execute_workflow(
    logger: logging.Logger,
    action: str,
    fn: Callable[[], Awaitable[TResponse]],
) -> TResponse:
    try:
        return await fn()
    except AIServiceError as exc:
        if int(exc.status_code) >= 500:
            logger.exception("AI service error while %s", action)
        else:
            logger.warning("Request error while %s: %s", action, exc.message)
        raise HTTPException(
            status_code=int(exc.status_code),
            detail=exc.message,
        ) from exc
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Unexpected error while %s", action)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An unexpected error occurred while {action}.",
        ) from exc
