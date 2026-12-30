"""The dashboard's HTTP client, tested without Streamlit."""
import httpx
import pytest

from dashboard import api_client as api


@pytest.fixture
def wired(client):
    api.set_client(client)
    yield client
    api.set_client(None)


def test_unreachable_api_gives_a_helpful_message():
    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    api.set_client(httpx.Client(base_url="http://127.0.0.1:9", transport=httpx.MockTransport(refuse)))
    try:
        with pytest.raises(api.ApiError, match="Can't reach the API"):
            api.health()
    finally:
        api.set_client(None)


def test_error_messages_come_from_the_api(wired):
    with pytest.raises(api.ApiError) as exc:
        api.run(999)
    assert exc.value.status_code == 404 and "not found" in exc.value.message.lower()


def test_validation_errors_are_readable(wired, golden_id):
    with pytest.raises(api.ApiError) as exc:
        api.start_run({"dataset_id": golden_id, "app_name": "", "connector": {"type": "mock"}})
    assert "app_name" in exc.value.message


def test_upload_and_case_round_trip(wired):
    csv_bytes = b"case_id,question,expected_answer\nc1,What is two plus two?,4\n"
    created = api.upload_dataset("uploaded", "1.0", "", "x.csv", csv_bytes)
    assert created["case_count"] == 1
    api.create_case(created["id"], {"case_id": "c2", "question": "What is three plus three?", "expected_answer": "6"})
    api.update_case(created["id"], "c2", {"expected_answer": "six"})
    assert api.cases(created["id"])["total"] == 2
    api.delete_case(created["id"], "c2")
    assert api.cases(created["id"])["total"] == 1
    assert b"c1" in api.export_dataset(created["id"], "csv")


def test_results_are_fetched_page_by_page(wired, golden_id):
    run = api.start_run({"dataset_id": golden_id, "app_name": "x", "connector": {"type": "mock"}})
    assert len(api.results(run["id"])) == 104
    assert len(api.results(run["id"], category="hallucination")) == 14


def test_reports_come_back_as_bytes(wired, golden_id):
    run = api.start_run({"dataset_id": golden_id, "app_name": "x", "connector": {"type": "mock"}, "limit_cases": 5})
    assert api.report(run["id"], "html").startswith(b"<!doctype html>")
    assert b'"results"' in api.report(run["id"], "json")
