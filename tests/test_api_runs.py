import json

from backend.services import run_service


def mock_request(dataset_id, **extra):
    return {"dataset_id": dataset_id, "app_name": "demo-rag", "connector": {"type": "mock"}, **extra}


def test_metric_catalog(client):
    names = {m["name"] for m in client.get("/evaluation/metrics").json()}
    assert "answer_token_f1" in names


def test_full_run_on_the_golden_dataset(client, golden_id):
    res = client.post("/runs", json=mock_request(golden_id, app_version="1.0", model_name="none"))
    assert res.status_code == 202
    assert res.json()["status"] == "pending"
    run_id = res.json()["id"]

    run = client.get(f"/runs/{run_id}").json()          # background task has finished by now
    assert run["status"] == "completed"
    assert run["total_cases"] == run["processed_cases"] == 104
    assert run["passed_cases"] + run["failed_cases"] + run["error_cases"] == 104
    assert run["dataset_name"] == "golden-qa" and run["dataset_version"] == "1.0"
    assert 0 < run["overall_score"] < 1
    assert set(run["summary"]["metric_averages"]) == {"answer_token_f1", "source_hit_rate", "abstains_when_unanswerable"}
    assert run["duration_s"] is not None

    page = client.get(f"/runs/{run_id}/results", params={"limit": 5}).json()
    assert page["total"] == 104 and len(page["items"]) == 5
    first = page["items"][0]
    assert first["actual_answer"] and first["retrieved_sources"]

    failed = client.get(f"/runs/{run_id}/results", params={"status": "failed"}).json()
    assert failed["total"] == run["failed_cases"]
    halluc = client.get(f"/runs/{run_id}/results", params={"category": "hallucination"}).json()
    assert halluc["total"] == 14


def test_degraded_app_scores_lower(client, golden_id):
    good = client.post("/runs", json=mock_request(golden_id)).json()["id"]
    bad = client.post("/runs", json=mock_request(golden_id, connector={"type": "mock", "degraded": True})).json()["id"]
    good_score = client.get(f"/runs/{good}").json()["overall_score"]
    bad_score = client.get(f"/runs/{bad}").json()["overall_score"]
    assert bad_score < good_score - 0.1


def test_filters_and_limits(client, golden_id):
    run_id = client.post("/runs", json=mock_request(golden_id, categories=["unanswerable"], limit_cases=5)).json()["id"]
    run = client.get(f"/runs/{run_id}").json()
    assert run["total_cases"] == 5
    assert run["summary"]["metric_averages"].keys() >= {"abstains_when_unanswerable"}


def test_custom_thresholds_are_stored(client, golden_id):
    body = mock_request(golden_id, metrics=["answer_token_f1"], thresholds={"answer_token_f1": 0.9}, limit_cases=10)
    run = client.get(f"/runs/{client.post('/runs', json=body).json()['id']}").json()
    assert run["config"]["thresholds"] == {"answer_token_f1": 0.9}
    assert run["config"]["metrics"] == ["answer_token_f1"]


def test_validation_errors(client, golden_id):
    assert client.post("/runs", json=mock_request(golden_id, metrics=["nope"])).status_code == 422
    assert client.post("/runs", json=mock_request(golden_id, thresholds={"source_hit_rate": 0.5},
                                                  metrics=["answer_token_f1"])).status_code == 422
    assert client.post("/runs", json=mock_request(golden_id, thresholds={"answer_token_f1": 1.5})).status_code == 422
    assert client.post("/runs", json=mock_request(999)).status_code == 404
    assert client.post("/runs", json={"dataset_id": golden_id, "app_name": "x", "connector": {"type": "ftp"}}).status_code == 422
    assert client.get("/runs/999").status_code == 404


def test_python_connector_is_blocked_by_default(client, golden_id):
    body = mock_request(golden_id, connector={"type": "python", "target": "tests.fake_apps:make_chain"})
    res = client.post("/runs", json=body)
    assert res.status_code == 422 and "disabled" in res.json()["detail"]


def test_python_connector_when_enabled(client, golden_id, monkeypatch):
    monkeypatch.setenv("EVAL_ALLOW_PYTHON_CONNECTORS", "true")
    from backend.config import get_settings
    get_settings.cache_clear()
    try:
        body = mock_request(golden_id, limit_cases=3, metrics=["answer_token_f1"],
                            connector={"type": "python", "target": "tests.fake_apps:make_chain"})
        run = client.get(f"/runs/{client.post('/runs', json=body).json()['id']}").json()
        assert run["status"] == "completed" and run["processed_cases"] == 3
    finally:
        get_settings.cache_clear()


def test_unreachable_http_app_gives_error_results_not_a_crash(client, golden_id):
    body = mock_request(golden_id, limit_cases=3, connector={"type": "http", "url": "http://127.0.0.1:9/chat", "timeout_s": 1})
    run = client.get(f"/runs/{client.post('/runs', json=body).json()['id']}").json()
    assert run["status"] == "completed"
    assert run["error_cases"] == 3
    results = client.get(f"/runs/{run['id']}/results").json()["items"]
    assert all(r["status"] == "error" and r["error"] for r in results)


def test_secrets_are_not_stored(client, golden_id, monkeypatch):
    monkeypatch.setenv("APP_TOKEN", "x")
    body = mock_request(golden_id, limit_cases=1, connector={
        "type": "http", "url": "http://127.0.0.1:9/chat", "timeout_s": 1,
        "headers": {"Authorization": "Bearer ${APP_TOKEN}", "X-Api-Key": "plain-secret-value"},
    })
    run = client.post("/runs", json=body).json()
    stored = json.dumps(client.get(f"/runs/{run['id']}").json())
    assert "plain-secret-value" not in stored
    assert "${APP_TOKEN}" in stored


def test_list_and_delete_runs(client, golden_id):
    run_id = client.post("/runs", json=mock_request(golden_id, limit_cases=2)).json()["id"]
    assert [r["id"] for r in client.get("/runs", params={"dataset_id": golden_id}).json()] == [run_id]
    assert client.delete(f"/runs/{run_id}").status_code == 204
    assert client.get(f"/runs/{run_id}").status_code == 404
    assert client.get(f"/runs/{run_id}/results").status_code == 404


def test_run_survives_dataset_deletion(client, golden_id):
    run_id = client.post("/runs", json=mock_request(golden_id, limit_cases=2)).json()["id"]
    client.delete(f"/datasets/{golden_id}")
    run = client.get(f"/runs/{run_id}").json()
    assert run["dataset_id"] is None and run["dataset_name"] == "golden-qa"
    assert client.get(f"/runs/{run_id}/results").json()["total"] == 2


def test_interrupted_runs_are_closed_on_startup(client, golden_id, session_factory):
    from database.models import EvaluationRun
    with session_factory() as db:
        db.add(EvaluationRun(dataset_id=golden_id, dataset_name="golden-qa", dataset_version="1.0",
                             app_name="x", status="running"))
        db.commit()
    assert run_service.mark_interrupted_runs(session_factory) == 1
    stuck = client.get("/runs").json()[0]
    assert stuck["status"] == "failed" and "restart" in stuck["error_message"]
