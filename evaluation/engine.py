"""Runs test cases through a connector and scores the answers."""
import logging
import math
from dataclasses import dataclass, field
from statistics import mean

from backend.schemas.cases import CaseIn
from connectors.base import AppConnector
from evaluation.registry import get_metric

log = logging.getLogger("evalharness.engine")


@dataclass
class CaseResult:
    case_id: str
    category: str
    question: str
    expected_answer: str
    status: str                                   # passed | failed | error
    actual_answer: str | None = None
    retrieved_context: list[str] = field(default_factory=list)
    retrieved_sources: list[str] = field(default_factory=list)
    scores: dict[str, float] = field(default_factory=dict)
    reasons: dict[str, str] = field(default_factory=dict)
    error: str | None = None
    latency_ms: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class EvaluationEngine:
    def __init__(self, connector: AppConnector, thresholds: dict[str, float]):
        """thresholds maps each metric to run onto the minimum score a case needs to pass it."""
        self.connector = connector
        self.thresholds = thresholds
        self._metrics = {name: get_metric(name) for name in thresholds}   # fails early on a typo

    def run_case(self, case: CaseIn) -> CaseResult:
        base = dict(case_id=case.case_id, category=case.category,
                    question=case.question, expected_answer=case.expected_answer)
        try:
            response = self.connector.ask(case.question)
        except Exception as exc:
            log.warning("case %s: app call failed: %s", case.case_id, exc)
            return CaseResult(**base, status="error", error=f"{type(exc).__name__}: {exc}"[:500])

        scores: dict[str, float] = {}
        reasons: dict[str, str] = {}
        problems: list[str] = []
        failed = False
        for name, metric in self._metrics.items():
            try:
                result = metric.fn(case, response)
            except Exception as exc:
                # keep the other metrics' scores; this case just can't be called pass or fail
                log.warning("case %s: metric %s failed: %s", case.case_id, name, exc)
                reasons[name] = f"metric error: {exc}"[:300]
                problems.append(f"{name}: {exc}")
                continue
            if result is None:
                continue
            scores[name] = round(min(1.0, max(0.0, result.score)), 4)
            reasons[name] = result.reason
            if scores[name] < self.thresholds[name]:
                failed = True

        status = "error" if problems else ("failed" if failed else "passed")
        return CaseResult(
            **base,
            status=status,
            actual_answer=response.answer,
            retrieved_context=response.retrieved_context,
            retrieved_sources=response.retrieved_sources,
            scores=scores,
            reasons=reasons,
            error="; ".join(problems)[:500] if problems else None,
            latency_ms=round(response.latency_ms, 2),
            prompt_tokens=response.prompt_tokens,
            completion_tokens=response.completion_tokens,
        )


def summarize(results: list[CaseResult]) -> dict:
    """Aggregate numbers for a run. overall_score is the mean of the per-metric averages."""
    per_metric: dict[str, list[float]] = {}
    for r in results:
        for name, score in r.scores.items():
            per_metric.setdefault(name, []).append(score)
    averages = {name: round(mean(values), 4) for name, values in per_metric.items()}

    latencies = sorted(r.latency_ms for r in results if r.latency_ms is not None)
    p95 = latencies[min(len(latencies) - 1, math.ceil(0.95 * len(latencies)) - 1)] if latencies else None
    tokens = [(r.prompt_tokens or 0) + (r.completion_tokens or 0) for r in results
              if r.prompt_tokens is not None or r.completion_tokens is not None]

    passed = sum(r.status == "passed" for r in results)
    return {
        "metric_averages": averages,
        "overall_score": round(mean(averages.values()), 4) if averages else None,
        "pass_rate": round(passed / len(results), 4) if results else None,
        "avg_latency_ms": round(mean(latencies), 2) if latencies else None,
        "p95_latency_ms": round(p95, 2) if p95 is not None else None,
        "total_tokens": sum(tokens) if tokens else None,
    }
