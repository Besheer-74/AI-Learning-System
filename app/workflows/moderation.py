import asyncio
import hashlib
import re
from collections import OrderedDict
from time import monotonic
from unicodedata import normalize
from weakref import WeakKeyDictionary

from pydantic import ValidationError

from app.core.config import settings
from app.core.exceptions import ModelConnectionError
from app.core.prompt_manager import prompt_manager
from app.models.llm import llm
from app.schemas.community import (
    ModerationFailure,
    ModerationRequest,
    ModerationResponse,
    ModerationVerdict,
)

_CONTACT = re.compile(
    r"[\w.+-]{1,64}@[\w-]{1,63}(?:\.[\w-]{1,63}){1,5}\b"
    r"|(?<!\w)(?:\+?\d{10,15}|(?:\+?\d{1,3}[ .-]?)?\(?\d{3,4}\)?[ .-]?\d{3,4}[ .-]?\d{4})(?!\w)"
)
_ARABIC = re.compile(r"[\u0621-\u064a]")
_URL = re.compile(r"https?://[^\s<>]+", re.IGNORECASE)
_INVISIBLE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060\u2066-\u2069\ufeff]")
_SCHEMA = ModerationVerdict.model_json_schema()
_TIMEOUT_SECONDS = 120
_CACHE_SECONDS = 120
_MAX_CACHED = 256
_MAX_PENDING = 4


def _local_review(text: str) -> ModerationResponse | None:
    normalized = _INVISIBLE.sub("", normalize("NFKC", text))
    if _CONTACT.search(normalized):
        return ModerationResponse(
            action="flag_for_review", categories=["pii_or_safety"], severity="medium",
            confidence=None, decision_source="rule", review_reason="sensitive_data",
            reason="Possible contact details need a privacy check before publication.",
        )
    links: dict[str, int] = {}
    for match in _URL.finditer(normalized):
        link = match.group().rstrip(".,!?;:)")
        links[link] = links.get(link, 0) + 1
        if links[link] >= 3:
            return ModerationResponse(
                action="flag_for_review", categories=["spam_or_scam"], severity="low",
                confidence=None, decision_source="rule", review_reason="repeated_links",
                reason="A repeated link needs review for possible spam.",
            )
    return None


def _fallback(code: ModerationFailure) -> ModerationResponse:
    return ModerationResponse(
        action="flag_for_review", categories=[], severity=None, confidence=None,
        decision_source="fallback", review_reason=code,
        reason="Automated review was inconclusive. Hold for a moderator.",
    )


def _apply_policy(verdict: ModerationVerdict) -> ModerationResponse:
    result = ModerationResponse(**verdict.model_dump(), decision_source="model")
    if verdict.confidence < 0.8:
        result.review_reason = "uncertain"
        result.reason = "Confidence is too low for an automatic decision."
    elif (
        verdict.action == "flag_for_review"
        or "pii_or_safety" in verdict.categories
        or (verdict.action == "reject" and (
            verdict.confidence < 0.9 or verdict.severity == "low"
            or verdict.categories == ["off_topic_or_low_quality"]
        ))
    ):
        result.review_reason = "policy"
    else:
        return result
    result.action = "flag_for_review"
    return result


async def _classify(request: ModerationRequest) -> ModerationResponse:
    if request.target_language is None:
        language = "Arabic" if _ARABIC.search(request.submission_text) else "English"
    else:
        language = "Arabic" if request.target_language in ("ar", "Arabic") else "English"
    messages = prompt_manager.build_moderation_messages(
        submission_text=request.submission_text,
        submission_type=request.submission_type,
        course_topic=request.course_topic,
        community_guidelines=request.community_guidelines,
        target_language=language,
    )
    estimated_tokens = sum(len(message["content"]) for message in messages) // 2
    if estimated_tokens + 256 > settings.LLM_NUM_CTX:
        return _fallback("context_limit")
    try:
        raw = await asyncio.wait_for(
            llm.agenerate(messages, json_schema=_SCHEMA, think=False, temperature=0, num_predict=160),
            timeout=_TIMEOUT_SECONDS,
        )
        verdict = ModerationVerdict.model_validate_json(raw)
    except asyncio.TimeoutError:
        return _fallback("timeout")
    except ModelConnectionError:
        return _fallback("model_unavailable")
    except ValidationError:
        return _fallback("invalid_output")
    reason = _INVISIBLE.sub("", normalize("NFKC", verdict.reason))
    if _CONTACT.search(reason) or _URL.search(reason):
        return _fallback("invalid_output")
    return _apply_policy(verdict)


class _ModerationQueue:
    def __init__(self) -> None:
        self.pending: dict[bytes, asyncio.Task[ModerationResponse]] = {}
        self.cache: OrderedDict[bytes, tuple[float, ModerationResponse]] = OrderedDict()

    async def _run(self, key: bytes, request: ModerationRequest) -> ModerationResponse:
        try:
            result = await _classify(request)
            if result.decision_source == "model":
                self.cache[key] = (monotonic() + _CACHE_SECONDS, result)
                if len(self.cache) > _MAX_CACHED:
                    self.cache.popitem(last=False)
            return result
        finally:
            self.pending.pop(key, None)

    async def evaluate(self, request: ModerationRequest) -> ModerationResponse:
        key = hashlib.sha256(request.model_dump_json().encode()).digest()
        cached = self.cache.get(key)
        if cached is not None:
            expires, result = cached
            if monotonic() < expires:
                return result.model_copy(deep=True)
            del self.cache[key]

        task = self.pending.get(key)
        if task is None:
            if len(self.pending) >= _MAX_PENDING:
                return _fallback("busy")
            task = asyncio.create_task(self._run(key, request))
            self.pending[key] = task
        result = await asyncio.shield(task)
        return result.model_copy(deep=True)


_queues: WeakKeyDictionary[asyncio.AbstractEventLoop, _ModerationQueue] = WeakKeyDictionary()


async def moderate_submission(request: ModerationRequest) -> ModerationResponse:
    local = _local_review(request.submission_text)
    if local is not None:
        return local
    loop = asyncio.get_running_loop()
    queue = _queues.get(loop)
    if queue is None:
        queue = _queues[loop] = _ModerationQueue()
    return await queue.evaluate(request)
