import json

import httpx
import pytest

from backend.config import get_settings
from connectors.api_connector import HttpConnector, extract_path, fill_template
from connectors.base import ConnectorError
from connectors.langchain_connector import RunnableConnector, load_target
from connectors.mock_connector import NO_ANSWER, MockRAGConnector


def mock_app(handler):
    return httpx.MockTransport(handler)


# ---- mock RAG app ----

def test_mock_app_answers_from_the_right_document():
    app = MockRAGConnector.from_file(get_settings().knowledge_base_path)
    resp = app.ask("Who created Git?")
    assert "doc_005" in resp.retrieved_sources
    assert "Linus Torvalds" in resp.answer


def test_mock_app_abstains_with_no_overlap():
    assert MockRAGConnector.from_file(get_settings().knowledge_base_path).ask("zzz qqq").answer == NO_ANSWER


def test_degraded_mock_retrieves_worse_documents():
    path = get_settings().knowledge_base_path
    good = MockRAGConnector.from_file(path).ask("Who created Git?")
    bad = MockRAGConnector.from_file(path, degraded=True).ask("Who created Git?")
    assert "doc_005" not in bad.retrieved_sources
    assert good.answer != bad.answer


# ---- HTTP connector ----

def test_path_extraction():
    data = {"choices": [{"message": {"content": "hi"}}]}
    assert extract_path(data, "choices.0.message.content") == "hi"
    with pytest.raises(ConnectorError, match="nothing at"):
        extract_path(data, "choices.3.message")


def test_template_substitution_is_recursive():
    out = fill_template({"q": "{{question}}", "msgs": [{"role": "user", "content": "Ask: {{question}}"}], "n": 3}, "why?")
    assert out == {"q": "why?", "msgs": [{"role": "user", "content": "Ask: why?"}], "n": 3}


def test_http_connector_maps_the_response():
    seen = {}

    def handler(request: httpx.Request):
        seen["body"] = json.loads(request.content)
        seen["auth"] = request.headers.get("authorization")
        return httpx.Response(200, json={
            "data": {"reply": "Paris", "docs": [{"text": "France..."}, {"text": "Capital..."}], "ids": ["d1", "d2"]},
            "usage": {"in": 12, "out": 3},
        })

    app = HttpConnector(
        "http://app.test/chat", headers={"Authorization": "Bearer abc"},
        request_template={"input": {"text": "{{question}}"}}, answer_path="data.reply",
        context_path="data.docs", sources_path="data.ids",
        prompt_tokens_path="usage.in", completion_tokens_path="usage.out",
        transport=mock_app(handler),
    )
    resp = app.ask("Capital of France?")
    assert seen["body"] == {"input": {"text": "Capital of France?"}}
    assert seen["auth"] == "Bearer abc"
    assert resp.answer == "Paris"
    assert resp.retrieved_context == ["France...", "Capital..."]
    assert resp.retrieved_sources == ["d1", "d2"]
    assert (resp.prompt_tokens, resp.completion_tokens) == (12, 3)
    assert resp.latency_ms >= 0


def test_http_connector_reads_secrets_from_environment(monkeypatch):
    monkeypatch.setenv("MY_APP_TOKEN", "s3cret")
    seen = {}

    def handler(request):
        seen["auth"] = request.headers["authorization"]
        return httpx.Response(200, json={"answer": "ok"})

    HttpConnector("http://x.test", headers={"Authorization": "Bearer ${MY_APP_TOKEN}"},
                  transport=mock_app(handler)).ask("hi")
    assert seen["auth"] == "Bearer s3cret"

    monkeypatch.delenv("MY_APP_TOKEN")
    with pytest.raises(ConnectorError, match="MY_APP_TOKEN"):
        HttpConnector("http://x.test", headers={"Authorization": "Bearer ${MY_APP_TOKEN}"})


@pytest.mark.parametrize("handler, message", [
    (lambda r: httpx.Response(500), "HTTP 500"),
    (lambda r: httpx.Response(200, text="not json"), "valid JSON"),
    (lambda r: httpx.Response(200, json={"other": 1}), "nothing at 'answer'"),
])
def test_http_connector_failures_become_connector_errors(handler, message):
    with pytest.raises(ConnectorError, match=message):
        HttpConnector("http://x.test", transport=mock_app(handler)).ask("hi")


def test_http_connector_timeout():
    def handler(request):
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(ConnectorError, match="no response within"):
        HttpConnector("http://x.test", timeout_s=2, transport=mock_app(handler)).ask("hi")


# ---- LangChain / LangGraph style runnables ----

def test_runnable_connector_with_dict_output():
    from tests.fake_apps import EchoChain
    resp = RunnableConnector(EchoChain()).ask("hello")
    assert resp.answer == "You asked: hello"
    assert resp.retrieved_context == ["some passage"]
    assert resp.retrieved_sources == ["doc_001"]


def test_runnable_connector_reads_document_objects():
    from tests.fake_apps import DocChain
    resp = RunnableConnector(DocChain()).ask("capital?")
    assert resp.answer == "Paris."
    assert resp.retrieved_context == ["France's capital is Paris."]
    assert resp.retrieved_sources == ["doc_x"]


def test_runnable_connector_reads_message_content():
    from tests.fake_apps import BareModel
    assert RunnableConnector(BareModel(), input_key=None).ask("hi").answer == "plain message answer"


def test_runnable_errors_are_wrapped():
    class Broken:
        def invoke(self, _):
            raise RuntimeError("boom")

    with pytest.raises(ConnectorError, match="boom"):
        RunnableConnector(Broken()).ask("x")


def test_load_target_handles_factory_and_instance():
    assert load_target("tests.fake_apps:make_chain").ask("hey").answer == "You asked: hey"
    assert load_target("tests.fake_apps:EchoChain").ask("hey").answer == "You asked: hey"
    with pytest.raises(ConnectorError):
        load_target("tests.fake_apps:missing")
