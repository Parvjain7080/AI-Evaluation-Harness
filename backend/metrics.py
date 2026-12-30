"""Prometheus metrics for the harness itself.

Label values are either a fixed vocabulary (a status, a verdict) or a route template such as
/runs/{run_id}. Dataset names, questions, answers and app names are never used as labels, so
nothing a user typed ends up in monitoring. Counters live in this process's memory, so run one
server process (the default) or the numbers will be split across workers.
"""
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

RUNS = Counter("evalharness_evaluation_runs_total", "Evaluation runs that finished, by final status.", ["status"])
RUN_FAILURES = Counter("evalharness_evaluation_failures_total", "Evaluation runs that crashed before finishing.")
GATE_VERDICTS = Counter("evalharness_gate_verdicts_total", "Quality gate verdicts for finished runs.", ["verdict"])
CASES = Counter("evalharness_test_cases_processed_total", "Test cases processed, by outcome.", ["status"])
RUNS_IN_PROGRESS = Gauge("evalharness_runs_in_progress", "Evaluation runs executing right now.")
RUN_DURATION = Histogram(
    "evalharness_evaluation_duration_seconds", "Wall-clock time of an evaluation run.",
    buckets=(1, 5, 15, 30, 60, 120, 300, 600, 1800, 3600),
)
LAST_SCORE = Gauge("evalharness_last_overall_score", "Overall score of the most recent completed run.")
LAST_PASS_RATE = Gauge("evalharness_last_pass_rate", "Pass rate of the most recent completed run.")

HTTP_REQUESTS = Counter("evalharness_http_requests_total", "API requests.", ["method", "route", "status"])
HTTP_LATENCY = Histogram(
    "evalharness_http_request_duration_seconds", "API response time.", ["method", "route"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10),
)

# make the fixed label values visible at zero, so rate() and dashboards work before the first event
for _status in ("completed", "failed"):
    RUNS.labels(status=_status)
for _verdict in ("passed", "failed"):
    GATE_VERDICTS.labels(verdict=_verdict)
for _outcome in ("passed", "failed", "error"):
    CASES.labels(status=_outcome)


def record_case(status: str) -> None:
    CASES.labels(status=status if status in ("passed", "failed", "error") else "error").inc()


def record_run_finished(status: str, verdict: str | None, duration_s: float | None,
                        overall_score: float | None, pass_rate: float | None) -> None:
    RUNS.labels(status="completed" if status == "completed" else "failed").inc()
    if status != "completed":
        RUN_FAILURES.inc()
    if verdict in ("passed", "failed"):
        GATE_VERDICTS.labels(verdict=verdict).inc()
    if duration_s is not None:
        RUN_DURATION.observe(duration_s)
    if status == "completed":
        if overall_score is not None:
            LAST_SCORE.set(overall_score)
        if pass_rate is not None:
            LAST_PASS_RATE.set(pass_rate)


def record_http(method: str, route: str, status_code: int, seconds: float) -> None:
    HTTP_REQUESTS.labels(method=method, route=route, status=str(status_code)).inc()
    HTTP_LATENCY.labels(method=method, route=route).observe(seconds)


def render() -> tuple[bytes, str]:
    return generate_latest(), CONTENT_TYPE_LATEST
