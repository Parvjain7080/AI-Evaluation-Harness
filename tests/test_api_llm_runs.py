import pytest

from backend.config import get_settings


def request(dataset_id, **extra):
    return {"dataset_id": dataset_id, "app_name": "demo", "connector": {"type": "mock"}, "limit_cases": 3, **extra}


def test_catalog_lists_kinds_and_defaults(client):
    catalog = {m["name"]: m for m in client.get("/evaluation/metrics").json()}
    assert catalog["answer_token_f1"]["kind"] == "lexical" and catalog["answer_token_f1"]["runs_by_default"]
    assert catalog["deepeval_faithfulness"]["kind"] == "llm" and not catalog["deepeval_faithfulness"]["runs_by_default"]
    assert {"ragas_context_recall", "deepeval_answer_correctness"} <= catalog.keys()


def test_default_run_does_not_use_llm_metrics(client, golden_id, no_ollama):
    run_id = client.post("/runs", json=request(golden_id)).json()["id"]       # Ollama is down, and that's fine
    run = client.get(f"/runs/{run_id}").json()
    assert run["status"] == "completed"
    assert all(not m.startswith(("deepeval", "ragas")) for m in run["config"]["metrics"])


def test_judge_status_endpoint(client, fake_ollama):
    body = client.get("/evaluation/judge").json()
    assert body["reachable"] and body["model_available"]
    assert body["model"] == get_settings().judge_model


def test_llm_metric_is_rejected_when_ollama_is_down(client, golden_id, no_ollama, monkeypatch):
    from backend.services import run_service
    monkeypatch.setattr(run_service, "package_installed", lambda name: True)   # isolate the Ollama check
    res = client.post("/runs", json=request(golden_id, metrics=["deepeval_faithfulness"]))
    assert res.status_code == 422
    assert "Ollama is not reachable" in res.json()["detail"]
    assert client.get("/runs").json() == []                                     # nothing was stored


def test_llm_metric_is_rejected_when_the_package_is_missing(client, golden_id, fake_ollama, monkeypatch):
    from backend.services import run_service
    monkeypatch.setattr(run_service, "package_installed", lambda name: False)
    res = client.post("/runs", json=request(golden_id, metrics=["ragas_faithfulness"]))
    assert res.status_code == 422
    assert "requirements-eval.txt" in res.json()["detail"]


def test_full_run_mixing_lexical_and_deepeval_metrics(client, golden_id, fake_ollama):
    pytest.importorskip("deepeval")
    body = request(golden_id, metrics=["answer_token_f1", "deepeval_answer_relevancy", "deepeval_faithfulness"],
                   thresholds={"deepeval_answer_relevancy": 0.4})
    run_id = client.post("/runs", json=body).json()["id"]
    run = client.get(f"/runs/{run_id}").json()
    assert run["status"] == "completed"
    assert run["config"]["thresholds"]["deepeval_answer_relevancy"] == 0.4
    averages = run["summary"]["metric_averages"]
    assert {"answer_token_f1", "deepeval_answer_relevancy", "deepeval_faithfulness"} <= averages.keys()
    item = client.get(f"/runs/{run_id}/results").json()["items"][0]
    assert 0 <= item["scores"]["deepeval_faithfulness"] <= 1


def test_full_run_with_ragas_metrics(client, golden_id, fake_ollama):
    pytest.importorskip("ragas")
    pytest.importorskip("instructor")
    body = request(golden_id, metrics=["ragas_faithfulness", "ragas_context_recall"])
    run = client.get(f"/runs/{client.post('/runs', json=body).json()['id']}").json()
    assert run["status"] == "completed"
    assert run["error_cases"] == 0
    assert run["summary"]["metric_averages"].keys() == {"ragas_faithfulness", "ragas_context_recall"}


def test_answer_relevancy_points_to_the_embeddings_requirements(client, golden_id, fake_ollama, monkeypatch):
    from backend.services import run_service
    monkeypatch.setattr(run_service, "package_installed", lambda name: name != "sentence_transformers")
    res = client.post("/runs", json=request(golden_id, metrics=["ragas_answer_relevancy"]))
    assert res.status_code == 422
    assert "sentence_transformers" in res.json()["detail"]
    assert "requirements-embeddings.txt" in res.json()["detail"]
