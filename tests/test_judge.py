import json

import httpx
import pytest
from pydantic import BaseModel

from backend.config import get_settings
from evaluation import judge
from evaluation.judge import JudgeError, OllamaChat, check_judge


class Verdict(BaseModel):
    verdict: str
    reason: str


def test_status_ready(fake_ollama):
    status = check_judge()
    assert status.reachable and status.model_available
    assert status.model == get_settings().judge_model


def test_status_when_ollama_is_down(no_ollama):
    status = check_judge()
    assert not status.reachable
    assert "ollama serve" in status.message


def test_status_when_model_is_missing():
    def handler(request):
        return httpx.Response(200, json={"models": [{"name": "some-other-model:1b"}]})

    judge.set_test_transport(httpx.MockTransport(handler))
    try:
        status = check_judge()
    finally:
        judge.set_test_transport(None)
    assert status.reachable and not status.model_available
    assert f"ollama pull {get_settings().judge_model}" in status.message


def test_untagged_model_name_matches_latest(monkeypatch):
    monkeypatch.setenv("EVAL_JUDGE_MODEL", "llama3")
    get_settings.cache_clear()
    judge.set_test_transport(httpx.MockTransport(lambda r: httpx.Response(200, json={"models": [{"name": "llama3:latest"}]})))
    try:
        assert check_judge().model_available
    finally:
        judge.set_test_transport(None)
        get_settings.cache_clear()


def test_chat_sends_schema_and_zero_temperature(fake_ollama):
    chat = OllamaChat("http://ollama.test", "some-model", 10)
    result = chat.chat("judge this", Verdict)
    assert isinstance(result, Verdict)
    sent = fake_ollama.CALLS[-1]
    assert sent["path"] == "/api/chat"
    assert sent["model"] == "some-model"
    assert sent["options"]["temperature"] == 0
    assert sent["stream"] is False
    assert sent["format"]["properties"].keys() == {"verdict", "reason"}
    assert sent["messages"][0]["content"] == "judge this"


def test_chat_without_schema_returns_text(fake_ollama):
    assert OllamaChat("http://ollama.test", "m", 10).chat("hello") == "plain text reply"


def test_unparseable_output_is_returned_raw_for_deepeval_to_repair():
    def handler(request):
        return httpx.Response(200, json={"message": {"content": "not json {"}})

    judge.set_test_transport(httpx.MockTransport(handler))
    try:
        assert OllamaChat("http://ollama.test", "m", 10).chat("x", Verdict) == "not json {"
    finally:
        judge.set_test_transport(None)


@pytest.mark.parametrize("handler, message", [
    (lambda r: httpx.Response(500), "HTTP 500"),
    (lambda r: httpx.Response(200, json={"unexpected": 1}), "unexpected format"),
])
def test_chat_errors_are_wrapped(handler, message):
    judge.set_test_transport(httpx.MockTransport(handler))
    try:
        with pytest.raises(JudgeError, match=message):
            OllamaChat("http://ollama.test", "m", 10).chat("x")
    finally:
        judge.set_test_transport(None)


def test_chat_timeout_message():
    def handler(request):
        raise httpx.ReadTimeout("slow", request=request)

    judge.set_test_transport(httpx.MockTransport(handler))
    try:
        with pytest.raises(JudgeError, match="timed out"):
            OllamaChat("http://ollama.test", "m", 1).chat("x")
    finally:
        judge.set_test_transport(None)
