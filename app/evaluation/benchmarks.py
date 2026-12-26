from __future__ import annotations

import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any

from app.evaluation.metrics import json_validity_rate, latency_summary


@dataclass(frozen=True, slots=True)
class BenchmarkCase:
    name: str
    payload: Any


@dataclass(frozen=True, slots=True)
class BenchmarkResult:
    total_cases: int
    succeeded: int
    failed: int
    validity_rate: float
    latency_ms: dict[str, float]


async def run_latency_benchmark(
    fn: Callable[[Any], Awaitable[Any]],
    cases: Sequence[BenchmarkCase],
) -> BenchmarkResult:
    latencies: list[float] = []
    outcomes: list[bool] = []
    for case in cases:
        start = time.perf_counter()
        try:
            await fn(case.payload)
            outcomes.append(True)
        except Exception:
            outcomes.append(False)
        finally:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            latencies.append(elapsed_ms)

    succeeded = sum(1 for ok in outcomes if ok)
    return BenchmarkResult(
        total_cases=len(cases),
        succeeded=succeeded,
        failed=len(cases) - succeeded,
        validity_rate=json_validity_rate(outcomes),
        latency_ms=latency_summary(latencies),
    )


__all__ = ["BenchmarkCase", "BenchmarkResult", "run_latency_benchmark"]
