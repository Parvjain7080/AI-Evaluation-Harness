"""LLM-judged metrics against the fake Ollama. Skipped when deepeval / ragas aren't installed."""
import pytest

pytest.importorskip("deepeval")
pytest.importorskip("ragas")
pytest.importorskip("openai")
pytest.importorskip("instructor")

from backend.schemas.cases import CaseIn  # noqa: E402
from connectors.base import AppResponse  # noqa: E402
from evaluation import deepeval_metrics as dm, judge, ragas_metrics as rm  # noqa: E402
from evaluation.registry import MetricResult, get_metric  # noqa: E402

CASE = CaseIn(
    case_id="a", question="Who created Git?", expected_answer="Linus Torvalds created Git.",
    expected_context=["Git was created by Linus Torvalds in 2005."], expected_sources=["doc_005"],
)
RESP = AppResponse(
    answer="Linus Torvalds created Git.", retrieved_sources=["doc_005"],
    retrieved_context=["Git was created by Linus Torvalds in 2005.", "An unrelated passage."],
)
NO_CONTEXT = AppResponse(answer="Paris.")
BARE_CASE = CaseIn(case_id="b", question="What is the capital of France?")

DEEPEVAL = ["deepeval_answer_relevancy", "deepeval_faithfulness", "deepeval_contextual_precision",
            "deepeval_contextual_recall", "deepeval_no_hallucination", "deepeval_answer_correctness"]
RAGAS = ["ragas_faithfulness", "ragas_context_precision", "ragas_context_recall", "ragas_factual_correctness"]


@pytest.mark.parametrize("name", DEEPEVAL + RAGAS)
def test_metric_runs_and_scores_between_0_and_1(fake_ollama, name):
    result = get_metric(name).fn(CASE, RESP)
    assert isinstance(result, MetricResult)
    assert 0.0 <= result.score <= 1.0


@pytest.mark.parametrize("name", [
    "deepeval_faithfulness", "deepeval_contextual_precision", "deepeval_contextual_recall",
    "ragas_faithfulness", "ragas_context_precision", "ragas_context_recall",
])
def test_retrieval_metrics_skip_when_nothing_was_retrieved(fake_ollama, name):
    assert get_metric(name).fn(CASE, NO_CONTEXT) is None
    assert fake_ollama.CALLS == []            # and the judge was never bothered


@pytest.mark.parametrize("name", [
    "deepeval_answer_correctness", "deepeval_contextual_precision", "ragas_factual_correctness",
    "deepeval_no_hallucination",
])
def test_reference_based_metrics_skip_without_a_reference(fake_ollama, name):
    assert get_metric(name).fn(BARE_CASE, RESP) is None


def test_deepeval_talks_to_the_native_endpoint_with_the_configured_model(fake_ollama):
    from evaluation.deepeval_metrics import deepeval_answer_relevancy
    deepeval_answer_relevancy(CASE, RESP)
    assert {c["path"] for c in fake_ollama.CALLS} == {"/api/chat"}
    assert all(c["options"]["temperature"] == 0 for c in fake_ollama.CALLS)


def test_ragas_uses_schema_constrained_openai_endpoint(fake_ollama):
    from evaluation.ragas_metrics import ragas_faithfulness
    ragas_faithfulness(CASE, RESP)
    assert {c["path"] for c in fake_ollama.CALLS} == {"/v1/chat/completions"}
    first = fake_ollama.CALLS[0]
    assert first["response_format"]["type"] == "json_schema"
    assert first["temperature"] == 0


def test_hallucination_score_keeps_deepeval_direction(fake_ollama, monkeypatch):
    """deepeval 4.x: 1.0 = no hallucination. If a future release flips this again, this test is the alarm."""
    monkeypatch.setattr(dm, "_measure", lambda metric, tc: MetricResult(0.2, "mostly contradicted"))
    assert dm.deepeval_no_hallucination(CASE, RESP).score == pytest.approx(0.2)


def test_hallucination_direction_in_the_installed_deepeval(fake_ollama):
    """Real metric, scripted judge: all verdicts 'yes' (agrees) must score 1, all 'no' (contradicts) must score 0."""
    import json
    from tests import fake_ollama as fake

    def scripted(verdict):
        def handler(request):
            import httpx
            body = json.loads(request.content or b"{}")
            props = (body.get("format") or {}).get("properties", {})
            if "verdicts" in props:
                out = {"verdicts": [{"verdict": verdict, "reason": "r"}]}
            else:
                out = fake.sample(body["format"]) if body.get("format") else "ok"
            return httpx.Response(200, json={"message": {"content": json.dumps(out) if not isinstance(out, str) else out}})
        return handler

    import httpx
    results = {}
    for verdict in ("yes", "no"):
        judge.set_test_transport(httpx.MockTransport(scripted(verdict)))
        results[verdict] = dm.deepeval_no_hallucination(CASE, RESP).score
    judge.set_test_transport(None)
    assert results == {"yes": 1.0, "no": 0.0}       # "yes" = agrees with the context


def test_deepeval_without_a_score_raises_a_clear_error():
    class NoScore:
        reason = None

        def measure(self, test_case, _show_indicator=False):
            return float("nan")

    with pytest.raises(judge.JudgeError, match="no score"):
        dm._measure(NoScore(), None)


def test_ragas_nan_raises_a_clear_error():
    class Result:
        value = float("nan")

    with pytest.raises(judge.JudgeError, match="no score"):
        rm._to_result(Result())


def test_ragas_answer_relevancy_with_stub_embeddings(fake_ollama, monkeypatch):
    from ragas.embeddings.base import BaseRagasEmbedding

    class Stub(BaseRagasEmbedding):
        def embed_text(self, text, **kwargs):
            return [1.0, 0.0, 0.0]

        async def aembed_text(self, text, **kwargs):
            return [1.0, 0.0, 0.0]

    monkeypatch.setattr(rm, "_embeddings", lambda model: Stub())
    result = rm.ragas_answer_relevancy(CASE, RESP)
    assert 0.0 <= result.score <= 1.0
