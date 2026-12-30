import csv
import io
import json

from evaluation import reports

RUN = {
    "id": 7, "app_name": "demo <app>", "app_version": "1.0", "model_name": "m", "dataset_name": "golden", "dataset_version": "1.0",
    "status": "completed", "started_at": "2026-01-01T00:00:00", "finished_at": "2026-01-01T00:01:00", "duration_s": 60.0,
    "total_cases": 3, "passed_cases": 1, "failed_cases": 1, "error_cases": 1, "overall_score": 0.5, "verdict": "failed",
    "summary": {"metric_averages": {"answer_token_f1": 0.5, "source_hit_rate": 0.5}, "pass_rate": 0.33, "avg_latency_ms": 12.0,
                "total_tokens": 100, "estimated_cost_usd": None},
    "config": {"thresholds": {"answer_token_f1": 0.5, "source_hit_rate": 1.0}, "judge_model": None},
    "verdict_details": {"verdict": "failed", "checks": [
        {"name": "overall_drop", "status": "failed", "message": "overall score fell", "actual": 0.2, "limit": 0.05},
        {"name": "baseline", "status": "passed", "message": "ok", "actual": None, "limit": None}]},
}


def result(case_id, status, **kw):
    base = {"case_id": case_id, "category": "rag_qa", "question": "What is X?", "expected_answer": "X is Y.",
            "actual_answer": "X is Z.", "retrieved_context": [], "retrieved_sources": ["doc_1"], "scores": {"answer_token_f1": 0.5},
            "reasons": {}, "status": status, "error": None, "latency_ms": 1.0, "prompt_tokens": 5, "completion_tokens": 2}
    return {**base, **kw}


RESULTS = [
    result("A", "passed", scores={"answer_token_f1": 1.0, "source_hit_rate": 1.0}),
    result("B", "failed", category="hallucination", question="<script>alert(1)</script>", scores={"answer_token_f1": 0.1, "source_hit_rate": 0.0}),
    result("C", "error", error="app is down", actual_answer=None, scores={}),
]
COMPARISON = {
    "baseline_run_id": 3, "candidate_run_id": 7, "baseline_label": "demo 0.9", "candidate_label": "demo 1.0",
    "overall": {"name": "overall_score", "baseline": 0.9, "candidate": 0.5, "change": -0.4},
    "pass_rate": {"name": "pass_rate", "baseline": 0.9, "candidate": 0.33, "change": -0.57},
    "latency_ms": {"name": "avg_latency_ms", "baseline": 10.0, "candidate": 12.0, "change": 2.0},
    "tokens": {"name": "total_tokens", "baseline": 90, "candidate": 100, "change": 10},
    "cost_usd": {"name": "estimated_cost_usd", "baseline": None, "candidate": None, "change": None},
    "dimensions": [{"name": "retrieval_quality", "baseline": 0.9, "candidate": 0.5, "change": -0.4}], "metrics": [],
    "compared_cases": 3, "regressed_count": 1, "fixed_count": 0, "fixed_cases": [], "warnings": ["different datasets: a vs b"],
    "regressed_cases": [{"case_id": "B", "category": "hallucination", "baseline_status": "passed", "candidate_status": "failed", "score_change": -0.9}],
}


def report(comparison=COMPARISON):
    return reports.build_report(RUN, RESULTS, comparison)


def test_json_is_valid_and_complete():
    data = json.loads(reports.to_json(report()))
    assert data["run"]["id"] == 7
    assert data["dimensions"]["retrieval_quality"] == 0.5
    assert [r["case_id"] for r in data["failed_cases"]] == ["B", "C"]
    assert data["recommendations"] and data["comparison"]["regressed_count"] == 1


def test_csv_has_one_row_per_case_and_a_column_per_metric():
    rows = list(csv.DictReader(io.StringIO(reports.to_csv(report()))))
    assert [r["case_id"] for r in rows] == ["A", "B", "C"]
    assert {"answer_token_f1", "source_hit_rate", "status", "latency_ms", "question"} <= rows[0].keys()
    assert rows[0]["source_hit_rate"] == "1.0" and rows[2]["source_hit_rate"] == ""


def test_csv_neutralises_spreadsheet_formulas():
    evil = [result("A", "failed", question="=HYPERLINK(\"http://evil\")", actual_answer="+cmd|' /C calc'!A0", error="@SUM(1)")]
    rows = list(csv.DictReader(io.StringIO(reports.to_csv(reports.build_report(RUN, evil, None)))))
    assert rows[0]["question"].startswith("'=") and rows[0]["actual_answer"].startswith("'+") and rows[0]["error"].startswith("'@")


def test_html_escapes_untrusted_text():
    page = reports.to_html(report())
    assert "<script>alert(1)</script>" not in page
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page
    assert "demo &lt;app&gt;" in page


def test_html_is_self_contained():
    page = reports.to_html(report())
    assert "<script" not in page
    assert "src=" not in page and "href=" not in page and "@import" not in page


def test_html_shows_the_main_sections():
    page = reports.to_html(report())
    for text in ["FAILED", "Metric scores", "Quality gate", "Regression analysis", "Failed test cases (2)",
                 "Hallucination examples", "Retrieval examples", "Recommendations", "different datasets"]:
        assert text in page, text


def test_html_without_a_baseline_has_no_regression_section():
    assert "Regression analysis" not in reports.to_html(report(comparison=None))


def test_recommendations_follow_the_scores():
    run = {**RUN, "summary": {"metric_averages": {"deepeval_faithfulness": 0.4, "source_hit_rate": 0.3, "abstains_when_unanswerable": 0.2}}}
    text = " ".join(reports.build_report(run, RESULTS, None)["recommendations"])
    assert "Faithfulness is low" in text and "Retrieval quality is low" in text and "decline" in text
    assert "failed the quality gate" in text and "ended in an error" in text


def test_clean_run_gets_a_neutral_recommendation():
    clean = {**RUN, "verdict": "passed", "error_cases": 0, "summary": {"metric_averages": {"answer_token_f1": 0.95}}}
    assert reports.build_report(clean, [], None)["recommendations"][0].startswith("No problems found")
