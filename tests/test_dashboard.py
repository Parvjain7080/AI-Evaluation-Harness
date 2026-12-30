"""Drives every dashboard page headlessly with Streamlit's AppTest, against the real API in-process."""
from pathlib import Path

import httpx
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from dashboard import api_client as api  # noqa: E402

VIEWS = Path(__file__).resolve().parent.parent / "dashboard" / "views"
ALL_PAGES = ["overview", "dataset_management", "run_evaluation", "evaluation_results", "regression_analysis", "evaluation_history"]


@pytest.fixture(autouse=True)
def wired(client):
    api.set_client(client)
    yield
    api.set_client(None)


def open_page(name: str) -> AppTest:
    return AppTest.from_file(str(VIEWS / f"{name}.py"), default_timeout=60).run()


def button(at: AppTest, label: str):
    return next(b for b in at.button if b.label == label)


def start_runs(client, dataset_id):
    """A baseline run and a degraded one, like a real before/after."""
    base = {"dataset_id": dataset_id, "app_name": "demo-rag"}
    good = client.post("/runs", json={**base, "app_version": "1.0", "connector": {"type": "mock"}}).json()["id"]
    client.post(f"/runs/{good}/baseline")
    bad = client.post("/runs", json={**base, "app_version": "2.0", "connector": {"type": "mock", "degraded": True}}).json()["id"]
    return good, bad


# ---- every page opens ----

@pytest.mark.parametrize("name", ALL_PAGES)
def test_pages_open_with_an_empty_database(name):
    at = open_page(name)
    assert not at.exception, at.exception


@pytest.mark.parametrize("name", ALL_PAGES)
def test_pages_open_with_data(client, golden_id, name):
    start_runs(client, golden_id)
    at = open_page(name)
    assert not at.exception, at.exception


@pytest.mark.parametrize("name", ALL_PAGES)
def test_pages_explain_when_the_api_is_down(name):
    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    api.set_client(httpx.Client(base_url="http://127.0.0.1:9", transport=httpx.MockTransport(refuse)))
    at = open_page(name)
    assert not at.exception
    assert any("Can't reach the API" in e.value for e in at.error)


@pytest.mark.parametrize("name", ALL_PAGES)
def test_pages_cope_with_runs_that_have_no_scores(client, golden_id, name):
    """Every test case errored (the app was down), so the runs finished with no scores at all."""
    body = {"dataset_id": golden_id, "app_name": "my-app", "limit_cases": 3,
            "connector": {"type": "http", "url": "http://127.0.0.1:9/chat", "timeout_s": 1}}
    ids = [client.post("/runs", json=body).json()["id"] for _ in range(2)]
    assert all(client.get(f"/runs/{i}").json()["summary"]["metric_averages"] == {} for i in ids)
    at = AppTest.from_file(str(VIEWS / f"{name}.py"), default_timeout=60)
    at.session_state["selected_run_id"] = ids[1]
    at.run()
    assert not at.exception, at.exception


def test_regression_page_explains_when_there_is_nothing_to_compare(client, golden_id):
    body = {"dataset_id": golden_id, "app_name": "my-app", "limit_cases": 3,
            "connector": {"type": "http", "url": "http://127.0.0.1:9/chat", "timeout_s": 1}}
    ids = [client.post("/runs", json=body).json()["id"] for _ in range(2)]
    at = AppTest.from_file(str(VIEWS / "regression_analysis.py"), default_timeout=60)
    at.session_state["selected_run_id"] = ids[1]
    at.run()
    assert any("no scores to compare" in i.value for i in at.info)


# ---- overview ----

def test_overview_numbers(client, golden_id):
    good, bad = start_runs(client, golden_id)
    at = open_page("overview")
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Test cases"] == "104"
    assert metrics["Evaluation runs"] == "2"
    assert metrics["Latest quality gate"] == "❌ FAILED"
    assert metrics["Overall quality score"] == f"{client.get(f'/runs/{bad}').json()['overall_score']:.3f}"


# ---- dataset management ----

def test_dataset_page_lists_cases_and_adds_one(client, golden_id):
    at = open_page("dataset_management")
    assert "104 matching test cases" in [c.value for c in at.caption]

    form_inputs = {t.label: t for t in at.text_input}
    form_inputs["Case ID"].set_value("UI-1")
    next(t for t in at.text_area if t.label == "Question").set_value("What does the dashboard test?")
    next(t for t in at.text_area if t.label == "Expected answer").set_value("Adding a case from the UI.")
    button(at, "Add test case").click()
    at.run()
    assert not at.exception, at.exception
    assert client.get(f"/datasets/{golden_id}/cases/UI-1").json()["expected_answer"] == "Adding a case from the UI."


def test_dataset_page_reports_a_bad_case(client, golden_id):
    at = open_page("dataset_management")
    {t.label: t for t in at.text_input}["Case ID"].set_value("bad id!")
    next(t for t in at.text_area if t.label == "Question").set_value("A perfectly fine question")
    button(at, "Add test case").click()
    at.run()
    assert any("case_id" in e.value for e in at.error)


def test_dataset_page_deletes_a_case_only_after_confirmation(client, golden_id):
    at = open_page("dataset_management")
    assert button(at, "Delete test case").disabled
    next(c for c in at.checkbox if c.label.startswith("Yes, delete TC-")).check()
    at.run()
    button(at, "Delete test case").click()
    at.run()
    assert client.get(f"/datasets/{golden_id}").json()["case_count"] == 103


# ---- run evaluation ----

def test_start_an_evaluation_from_the_page(client, golden_id):
    at = open_page("run_evaluation")
    next(n for n in at.number_input if n.label.startswith("Only the first N")).set_value(10)
    button(at, "Start evaluation").click()
    at.run()
    assert not at.exception, at.exception
    runs = client.get("/runs").json()
    assert len(runs) == 1 and runs[0]["status"] == "completed" and runs[0]["total_cases"] == 10
    assert any("finished" in s.value for s in at.success)
    assert at.session_state["selected_run_id"] == runs[0]["id"]


def test_run_page_shows_a_failing_verdict_for_a_bad_gate(client, golden_id):
    client.put("/gates/strict", json={"min_overall_score": 0.99})
    at = open_page("run_evaluation")
    next(s for s in at.selectbox if s.label == "Quality gate").select("strict")
    next(n for n in at.number_input if n.label.startswith("Only the first N")).set_value(5)
    button(at, "Start evaluation").click()
    at.run()
    assert any("FAILED" in e.value for e in at.error)


def test_run_page_surfaces_api_errors(client, golden_id):
    at = open_page("run_evaluation")
    at.radio[0].set_value("HTTP API")
    at.run()
    button(at, "Start evaluation").click()
    at.run()                                                     # no URL was entered
    assert at.error, "expected the API's complaint about the connector to be shown"


# ---- results, regression, history ----

def test_results_page_for_a_finished_run(client, golden_id):
    start_runs(client, golden_id)
    at = open_page("evaluation_results")
    assert not at.exception, at.exception
    labels = {m.label for m in at.metric}
    assert {"Overall score", "Pass rate", "Errors"} <= labels
    assert len(at.tabs) == 5


def test_results_page_opens_the_run_you_just_started(client, golden_id):
    good, bad = start_runs(client, golden_id)
    at = AppTest.from_file(str(VIEWS / "evaluation_results.py"), default_timeout=60)
    at.session_state["selected_run_id"] = good
    at.run()
    assert at.selectbox[0].value["id"] == good


def test_regression_page_flags_the_bad_version(client, golden_id):
    good, bad = start_runs(client, golden_id)
    at = AppTest.from_file(str(VIEWS / "regression_analysis.py"), default_timeout=60)
    at.session_state["selected_run_id"] = bad
    at.run()
    assert not at.exception, at.exception
    assert any("FAILED" in e.value for e in at.error)
    assert any("got worse" in s.value for s in at.subheader)
    assert at.selectbox[1].value["id"] == good          # the flagged baseline is preselected


def test_regression_page_can_make_a_run_the_baseline(client, golden_id):
    good, bad = start_runs(client, golden_id)
    at = AppTest.from_file(str(VIEWS / "regression_analysis.py"), default_timeout=60)
    at.session_state["selected_run_id"] = bad
    at.run()
    button(at, "Make this run the baseline").click()
    at.run()
    assert client.get(f"/runs/{bad}").json()["is_baseline"] is True


def test_regression_page_rechecks_with_another_gate(client, golden_id):
    good, bad = start_runs(client, golden_id)
    client.put("/gates/lenient", json={"max_overall_drop": None, "max_score_drop": None, "max_pass_rate_drop": None})
    at = AppTest.from_file(str(VIEWS / "regression_analysis.py"), default_timeout=60)
    at.session_state["selected_run_id"] = bad
    at.run()
    next(s for s in at.selectbox if s.label.startswith("Re-check")).select("lenient")
    button(at, "Re-check").click()
    at.run()
    assert client.get(f"/runs/{bad}").json()["verdict"] == "passed"


def test_history_page_deletes_a_run_after_confirmation(client, golden_id):
    good, bad = start_runs(client, golden_id)
    at = open_page("evaluation_history")
    assert button(at, "Delete run").disabled
    next(c for c in at.checkbox if c.label.startswith("Yes, delete run")).check()
    at.run()
    button(at, "Delete run").click()
    at.run()
    assert len(client.get("/runs").json()) == 1


def test_the_navigation_entry_point_opens_on_the_overview(client, golden_id):
    at = AppTest.from_file(str(VIEWS.parent / "app.py"), default_timeout=60).run()
    assert not at.exception, at.exception
    assert at.title[0].value == "Overview"
