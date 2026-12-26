from __future__ import annotations

import math
import re
from collections.abc import Sequence

_CITATION_TAG_RE = re.compile(r"\[Source\s+(\d+)\]")


def retrieval_hit_rate(
    retrieved_lists: Sequence[Sequence[str]],
    relevant_sets: Sequence[set[str]],
) -> float:
    if not retrieved_lists:
        return 0.0
    hits = sum(
        1
        for retrieved, relevant in zip(retrieved_lists, relevant_sets, strict=True)
        if any(item in relevant for item in retrieved)
    )
    return round(hits / len(retrieved_lists), 4)


def mean_reciprocal_rank(
    retrieved_lists: Sequence[Sequence[str]],
    relevant_sets: Sequence[set[str]],
) -> float:
    if not retrieved_lists:
        return 0.0
    total = 0.0
    for retrieved, relevant in zip(retrieved_lists, relevant_sets, strict=True):
        rr = 0.0
        for rank, item in enumerate(retrieved, start=1):
            if item in relevant:
                rr = 1.0 / rank
                break
        total += rr
    return round(total / len(retrieved_lists), 4)


def citation_grounding_rate(answer: str, num_sources: int) -> float:
    cited = [int(match) for match in _CITATION_TAG_RE.findall(answer)]
    if not cited:
        return 0.0 if num_sources > 0 else 1.0
    valid = sum(1 for idx in cited if 1 <= idx <= num_sources)
    return round(valid / len(cited), 4)


def json_validity_rate(outcomes: Sequence[bool]) -> float:
    if not outcomes:
        return 0.0
    return round(sum(1 for ok in outcomes if ok) / len(outcomes), 4)


def latency_summary(latencies_ms: Sequence[float]) -> dict[str, float]:
    if not latencies_ms:
        return {"p50_ms": 0.0, "p95_ms": 0.0, "mean_ms": 0.0, "max_ms": 0.0}
    ordered = sorted(float(x) for x in latencies_ms)
    count = len(ordered)

    def _percentile(p: float) -> float:
        idx = max(0, min(count - 1, math.ceil(p * count) - 1))
        return round(ordered[idx], 2)

    return {
        "p50_ms": _percentile(0.50),
        "p95_ms": _percentile(0.95),
        "mean_ms": round(sum(ordered) / count, 2),
        "max_ms": round(ordered[-1], 2),
    }


__all__ = [
    "citation_grounding_rate",
    "json_validity_rate",
    "latency_summary",
    "mean_reciprocal_rank",
    "retrieval_hit_rate",
]
