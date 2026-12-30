"""Writes the Grafana dashboard JSON.   python monitoring/build_dashboard.py"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "grafana" / "dashboards" / "evaluation-harness.json"
DS = {"type": "prometheus", "uid": "prometheus"}
RATE = "$__rate_interval"
_next_id = 0


def _id() -> int:
    global _next_id
    _next_id += 1
    return _next_id


def _targets(items: list[tuple[str, str]]) -> list[dict]:
    return [{"datasource": DS, "expr": expr, "legendFormat": legend, "refId": chr(65 + i)} for i, (expr, legend) in enumerate(items)]


def stat(title: str, expr: str, x: int, y: int, unit: str = "none", decimals: int | None = None) -> dict:
    defaults: dict = {"unit": unit}
    if decimals is not None:
        defaults["decimals"] = decimals
    return {
        "id": _id(), "type": "stat", "title": title, "datasource": DS, "gridPos": {"x": x, "y": y, "w": 4, "h": 4},
        "targets": _targets([(expr, "")]), "fieldConfig": {"defaults": defaults, "overrides": []},
        "options": {"reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False}, "colorMode": "value"},
    }


def series(title: str, items: list[tuple[str, str]], x: int, y: int, unit: str = "none", w: int = 12) -> dict:
    return {
        "id": _id(), "type": "timeseries", "title": title, "datasource": DS, "gridPos": {"x": x, "y": y, "w": w, "h": 8},
        "targets": _targets(items), "fieldConfig": {"defaults": {"unit": unit}, "overrides": []},
        "options": {"legend": {"displayMode": "list", "placement": "bottom"}, "tooltip": {"mode": "multi"}},
    }


PANELS = [
    stat("Evaluation runs (total)", "sum(evalharness_evaluation_runs_total)", 0, 0),
    stat("Crashed runs", "evalharness_evaluation_failures_total", 4, 0),
    stat("Runs in progress", "evalharness_runs_in_progress", 8, 0),
    stat("Quality gate failures", 'evalharness_gate_verdicts_total{verdict="failed"}', 12, 0),
    stat("Last overall score", "evalharness_last_overall_score", 16, 0, decimals=3),
    stat("Last pass rate", "evalharness_last_pass_rate", 20, 0, unit="percentunit"),

    series("Runs finished, by status", [(f"sum by (status) (increase(evalharness_evaluation_runs_total[{RATE}]))", "{{status}}")], 0, 4),
    series("Quality gate verdicts", [(f"sum by (verdict) (increase(evalharness_gate_verdicts_total[{RATE}]))", "{{verdict}}")], 12, 4),

    series("Test cases processed per second", [(f"sum by (status) (rate(evalharness_test_cases_processed_total[{RATE}]))", "{{status}}")], 0, 12),
    series("Average evaluation duration", [(
        f"sum(rate(evalharness_evaluation_duration_seconds_sum[{RATE}])) / sum(rate(evalharness_evaluation_duration_seconds_count[{RATE}]))",
        "average")], 12, 12, unit="s"),

    series("Quality of the latest run", [("evalharness_last_overall_score", "overall score"), ("evalharness_last_pass_rate", "pass rate")], 0, 20),
    series("API errors (5xx) per second", [(f'sum(rate(evalharness_http_requests_total{{status=~"5.."}}[{RATE}]))', "5xx")], 12, 20),

    series("API requests per second, by route", [(f"sum by (route) (rate(evalharness_http_requests_total[{RATE}]))", "{{route}}")], 0, 28),
    series("API response time (p95), by route", [(
        f"histogram_quantile(0.95, sum by (le, route) (rate(evalharness_http_request_duration_seconds_bucket[{RATE}])))", "{{route}}")], 12, 28, unit="s"),
]

DASHBOARD = {
    "uid": "eval-harness", "title": "AI Evaluation Harness", "tags": ["evaluation", "llm"], "timezone": "browser",
    "schemaVersion": 39, "version": 1, "refresh": "10s", "time": {"from": "now-1h", "to": "now"},
    "editable": True, "panels": PANELS, "templating": {"list": []}, "annotations": {"list": []},
}

if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(DASHBOARD, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(PANELS)} panels)")
