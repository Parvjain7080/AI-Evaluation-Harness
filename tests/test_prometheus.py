import pytest
from prometheus_client import REGISTRY

from backend.services import run_service


def sample(name, **labels):
    return REGISTRY.get_sample_value(name, labels) or 0.0


def request_count(route, status, method="GET"):
    return sample("evalharness_http_requests_total", method=method, route=route, status=str(status))


def start(client, dataset_id, **extra):
    body = {"dataset_id": dataset_id, "app_name": "demo-rag", "connector": {"type": "mock"}, **extra}
    res = client.post("/runs", json=body)
    assert res.status_code == 202, res.text
    return client.get(f"/runs/{res.json()['id']}").json()


def test_metrics_endpoint_exposes_the_expected_series(client):
    res = client.get("/metrics")
    assert res.status_code == 200
    assert res.headers["content-type"].startswith("text/plain")
    for name in ["evalharness_evaluation_runs_total", "evalharness_evaluation_failures_total",
                 "evalharness_test_cases_processed_total", "evalharness_evaluation_duration_seconds",
                 "evalharness_http_requests_total", "evalharness_http_request_duration_seconds",
                 "evalharness_runs_in_progress", "evalharness_gate_verdicts_total"]:
        assert name in res.text, name


def test_requests_are_counted_by_route_template_not_by_id(client):
    before = request_count("/runs/{run_id}", 404)
    client.get("/runs/123456")
    assert request_count("/runs/{run_id}", 404) == before + 1
    assert "123456" not in client.get("/metrics").text


def test_unknown_paths_share_one_label(client):
    before = request_count("unmatched", 404)
    client.get("/some/made/up/path")
    client.get("/another/one")
    assert request_count("unmatched", 404) == before + 2
    assert "made/up" not in client.get("/metrics").text


def test_the_metrics_endpoint_does_not_count_itself(client):
    client.get("/metrics")
    assert request_count("/metrics", 200) == 0


def test_latency_is_recorded(client):
    before = sample("evalharness_http_request_duration_seconds_count", method="GET", route="/health")
    client.get("/health")
    assert sample("evalharness_http_request_duration_seconds_count", method="GET", route="/health") == before + 1


def test_a_finished_run_updates_the_run_metrics(client, golden_id):
    runs0 = sample("evalharness_evaluation_runs_total", status="completed")
    verdicts0 = sample("evalharness_gate_verdicts_total", verdict="passed")
    cases0 = sum(sample("evalharness_test_cases_processed_total", status=s) for s in ("passed", "failed", "error"))
    duration0 = sample("evalharness_evaluation_duration_seconds_count")
    in_progress0 = sample("evalharness_runs_in_progress")

    run = start(client, golden_id, limit_cases=20)

    assert sample("evalharness_evaluation_runs_total", status="completed") == runs0 + 1
    assert sample("evalharness_gate_verdicts_total", verdict="passed") == verdicts0 + 1
    cases1 = sum(sample("evalharness_test_cases_processed_total", status=s) for s in ("passed", "failed", "error"))
    assert cases1 == cases0 + 20
    assert sample("evalharness_evaluation_duration_seconds_count") == duration0 + 1
    assert sample("evalharness_runs_in_progress") == in_progress0
    assert sample("evalharness_last_overall_score") == pytest.approx(run["overall_score"])


def test_a_crashed_run_counts_as_a_failure(client, golden_id, monkeypatch):
    real = run_service.build_connector
    calls = {"n": 0}

    def flaky(config):
        calls["n"] += 1
        if calls["n"] > 1:          # the first call is the up-front check in create_run
            raise RuntimeError("boom")
        return real(config)

    monkeypatch.setattr(run_service, "build_connector", flaky)
    failures0 = sample("evalharness_evaluation_failures_total")
    failed_runs0 = sample("evalharness_evaluation_runs_total", status="failed")
    in_progress0 = sample("evalharness_runs_in_progress")

    run = start(client, golden_id, limit_cases=3)

    assert run["status"] == "failed"
    assert sample("evalharness_evaluation_failures_total") == failures0 + 1
    assert sample("evalharness_evaluation_runs_total", status="failed") == failed_runs0 + 1
    assert sample("evalharness_runs_in_progress") == in_progress0


def test_nothing_the_user_typed_reaches_the_metrics(client, golden_id):
    start(client, golden_id, app_name="very-secret-app", app_version="9.9.9-private", model_name="private-model", limit_cases=3)
    text = client.get("/metrics").text
    for secret in ["very-secret-app", "9.9.9-private", "private-model", "golden-qa", "Who created"]:
        assert secret not in text
