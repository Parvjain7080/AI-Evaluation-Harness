import csv
import io
import json

import pytest


def start(client, dataset_id, **extra):
    body = {"dataset_id": dataset_id, "app_name": "demo-rag", "app_version": "1.0", "connector": {"type": "mock"}, **extra}
    res = client.post("/runs", json=body)
    assert res.status_code == 202, res.text
    return client.get(f"/runs/{res.json()['id']}").json()


def degraded(client, dataset_id, **extra):
    return start(client, dataset_id, app_version="2.0", connector={"type": "mock", "degraded": True}, **extra)


# ---- gates ----

def test_default_gate_exists_with_sensible_values(client):
    gates = client.get("/gates").json()
    assert [g["name"] for g in gates] == ["default"]
    assert gates[0]["config"]["max_overall_drop"] == 0.05


def test_gate_crud(client):
    strict = {"min_overall_score": 0.9, "max_overall_drop": 0.01}
    res = client.put("/gates/strict", json=strict)
    assert res.status_code == 200 and res.json()["config"]["min_overall_score"] == 0.9
    assert client.get("/gates/strict").json()["config"]["max_overall_drop"] == 0.01
    assert client.put("/gates/strict", json={"min_overall_score": 0.5}).json()["config"]["min_overall_score"] == 0.5
    assert client.delete("/gates/strict").status_code == 204
    assert client.get("/gates/strict").status_code == 404


def test_gate_validation_and_protection(client):
    assert client.put("/gates/bad", json={"min_overall_score": 7}).status_code == 422
    assert client.put("/gates/bad", json={"min_scores": {"faithfulness": 3}}).status_code == 422
    assert client.delete("/gates/default").status_code == 422


def test_unknown_gate_on_a_run_is_404(client, golden_id):
    body = {"dataset_id": golden_id, "app_name": "x", "connector": {"type": "mock"}, "gate": "nope"}
    assert client.post("/runs", json=body).status_code == 404


# ---- verdicts ----

def test_first_run_has_no_baseline_and_passes_the_default_gate(client, golden_id):
    run = start(client, golden_id)
    assert run["verdict"] == "passed" and run["baseline_run_id"] is None
    skipped = [c for c in run["verdict_details"]["checks"] if c["status"] == "skipped"]
    assert skipped and "no baseline" in skipped[0]["message"]


def test_a_much_worse_version_fails_against_the_baseline(client, golden_id):
    good = start(client, golden_id)
    assert client.post(f"/runs/{good['id']}/baseline").json()["is_baseline"] is True

    bad = degraded(client, golden_id)
    assert bad["baseline_run_id"] == good["id"]
    assert bad["verdict"] == "failed"
    failed = {c["name"] for c in bad["verdict_details"]["checks"] if c["status"] == "failed"}
    assert {"overall_drop", "score_drop:retrieval_quality", "pass_rate_drop"} <= failed


def test_the_same_version_passes_against_its_own_baseline(client, golden_id):
    base = start(client, golden_id)
    client.post(f"/runs/{base['id']}/baseline")
    again = start(client, golden_id)
    assert again["verdict"] == "passed" and again["baseline_run_id"] == base["id"]


def test_a_gate_is_copied_into_the_run(client, golden_id):
    client.put("/gates/strict", json={"min_overall_score": 0.99})
    run = start(client, golden_id, gate="strict")
    assert run["verdict"] == "failed"
    assert run["config"]["gate"]["name"] == "strict"
    client.put("/gates/strict", json={})                       # loosen it afterwards
    assert client.get(f"/runs/{run['id']}").json()["verdict"] == "failed"      # history is unchanged


def test_re_evaluating_with_another_gate_changes_the_verdict(client, golden_id):
    client.put("/gates/strict", json={"min_overall_score": 0.99})
    run = start(client, golden_id, gate="strict")
    assert run["verdict"] == "failed"
    relaxed = client.post(f"/runs/{run['id']}/evaluate", params={"gate": "default"}).json()
    assert relaxed["verdict"] == "passed" and relaxed["config"]["gate"]["name"] == "default"


def test_explicit_baseline_overrides_the_flagged_one(client, golden_id):
    first, second = start(client, golden_id), degraded(client, golden_id)
    client.post(f"/runs/{first['id']}/baseline")
    third = start(client, golden_id, baseline_run_id=second["id"])
    assert third["baseline_run_id"] == second["id"] and third["verdict"] == "passed"      # better than a bad baseline


def test_use_baseline_false_skips_the_flagged_baseline(client, golden_id):
    base = start(client, golden_id)
    client.post(f"/runs/{base['id']}/baseline")
    assert start(client, golden_id, use_baseline=False)["baseline_run_id"] is None


def test_only_one_baseline_per_app_and_dataset(client, golden_id):
    a, b = start(client, golden_id), start(client, golden_id)
    client.post(f"/runs/{a['id']}/baseline")
    client.post(f"/runs/{b['id']}/baseline")
    flags = {r["id"]: r["is_baseline"] for r in client.get("/runs").json()}
    assert flags[a["id"]] is False and flags[b["id"]] is True
    client.delete(f"/runs/{b['id']}/baseline")
    assert client.get(f"/runs/{b['id']}").json()["is_baseline"] is False


def test_a_run_that_cannot_reach_the_app_fails_the_gate(client, golden_id):
    run = start(client, golden_id, limit_cases=4, connector={"type": "http", "url": "http://127.0.0.1:9/x", "timeout_s": 1})
    assert run["verdict"] == "failed"
    assert any(c["name"] == "error_rate" and c["status"] == "failed" for c in run["verdict_details"]["checks"])


def test_pending_or_missing_runs_cannot_be_baselines(client, golden_id):
    assert client.post("/runs/999/baseline").status_code == 404
    assert client.post("/runs/999/evaluate").status_code == 404
    run = start(client, golden_id)
    assert client.post(f"/runs/{run['id']}/evaluate", params={"baseline_run_id": run["id"]}).status_code == 422


def test_estimated_cost_uses_the_price_you_give(client, golden_id):
    run = start(client, golden_id, limit_cases=10, cost_per_1k_tokens=0.5)
    tokens = run["summary"]["total_tokens"]
    assert run["summary"]["estimated_cost_usd"] == pytest.approx(tokens / 1000 * 0.5, abs=1e-6)
    assert start(client, golden_id, limit_cases=2)["summary"]["estimated_cost_usd"] is None


# ---- compare ----

def test_compare_endpoint(client, golden_id):
    good, bad = start(client, golden_id), degraded(client, golden_id)
    body = client.get("/compare", params={"baseline_id": good["id"], "candidate_id": bad["id"]}).json()
    assert body["overall"]["change"] < -0.3
    assert body["compared_cases"] == 104 and body["regressed_count"] > 0
    names = {d["name"] for d in body["dimensions"]}
    assert {"answer_correctness", "retrieval_quality", "hallucination_resistance"} <= names
    assert body["regressed_cases"][0]["baseline_status"] == "passed"
    assert len(body["regressed_cases"]) <= 100


def test_compare_validates_ids(client, golden_id):
    run = start(client, golden_id)
    assert client.get("/compare", params={"baseline_id": 999, "candidate_id": run["id"]}).status_code == 404
    assert client.get("/compare", params={"baseline_id": run["id"]}).status_code == 422


# ---- reports ----

def test_reports_in_all_three_formats(client, golden_id):
    good = start(client, golden_id)
    client.post(f"/runs/{good['id']}/baseline")
    bad = degraded(client, golden_id)

    res = client.get(f"/runs/{bad['id']}/report", params={"format": "json"})
    assert res.headers["content-type"].startswith("application/json")
    assert f'run-{bad["id"]}-report.json' in res.headers["content-disposition"]
    data = json.loads(res.text)
    assert data["run"]["verdict"] == "failed" and data["comparison"]["baseline_run_id"] == good["id"]
    assert len(data["results"]) == 104 and data["recommendations"]

    res = client.get(f"/runs/{bad['id']}/report", params={"format": "csv"})
    assert res.headers["content-type"].startswith("text/csv")
    assert len(list(csv.DictReader(io.StringIO(res.text)))) == 104

    res = client.get(f"/runs/{bad['id']}/report")                         # html is the default
    assert res.headers["content-type"].startswith("text/html")
    assert "FAILED" in res.text and "Regression analysis" in res.text and "Quality gate" in res.text


def test_report_errors(client, golden_id):
    assert client.get("/runs/999/report").status_code == 404
    run = start(client, golden_id, limit_cases=2)
    assert client.get(f"/runs/{run['id']}/report", params={"format": "pdf"}).status_code == 422


def test_report_script_writes_files_and_sets_the_exit_code(client, golden_id, session_factory, tmp_path, monkeypatch):
    from scripts import report as script

    good = start(client, golden_id)
    client.post(f"/runs/{good['id']}/baseline")
    bad = degraded(client, golden_id)
    monkeypatch.setattr(script, "SessionLocal", session_factory)
    monkeypatch.setattr(script, "init_db", lambda: None)

    assert script.main(["--run", str(good["id"]), "--out", str(tmp_path), "--check"]) == 0
    assert {p.suffix for p in tmp_path.iterdir()} == {".json", ".csv", ".html"}
    assert script.main(["--run", str(bad["id"]), "--format", "json", "--out", str(tmp_path), "--check"]) == 1
    assert script.main(["--run", "999", "--out", str(tmp_path)]) == 2
