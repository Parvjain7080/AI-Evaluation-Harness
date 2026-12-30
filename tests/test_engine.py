from backend.schemas.cases import CaseIn
from connectors.base import AppConnector, AppResponse
from evaluation.engine import EvaluationEngine, summarize


class Scripted(AppConnector):
    def __init__(self, answers):
        self.answers = answers

    def ask(self, question):
        value = self.answers[question]
        if isinstance(value, Exception):
            raise value
        return AppResponse(answer=value, retrieved_sources=["d1"], latency_ms=10, prompt_tokens=5, completion_tokens=2)


def make(question, expected, **kw):
    return CaseIn(case_id=question.replace(" ", "-"), question=question, expected_answer=expected, **kw)


def test_pass_and_fail_follow_thresholds():
    app = Scripted({"qq one": "red apple", "qq two": "blue"})
    engine = EvaluationEngine(app, {"answer_token_f1": 0.8})
    assert engine.run_case(make("qq one", "red apple")).status == "passed"
    assert engine.run_case(make("qq two", "green pear")).status == "failed"


def test_threshold_boundary_is_inclusive():
    app = Scripted({"qqq": "red"})
    result = EvaluationEngine(app, {"answer_token_f1": 1.0}).run_case(make("qqq", "red"))
    assert result.scores["answer_token_f1"] == 1.0 and result.status == "passed"


def test_connector_error_is_recorded_not_raised():
    app = Scripted({"qqq": RuntimeError("app is down")})
    result = EvaluationEngine(app, {"answer_token_f1": 0.5}).run_case(make("qqq", "x"))
    assert result.status == "error"
    assert "app is down" in result.error


def test_inapplicable_metrics_are_skipped():
    app = Scripted({"qqq": "red"})
    result = EvaluationEngine(app, {"answer_token_f1": 0.5, "source_hit_rate": 1.0}).run_case(make("qqq", "red"))
    assert set(result.scores) == {"answer_token_f1"}


def test_unknown_metric_fails_at_construction():
    import pytest
    from evaluation.registry import UnknownMetricError
    with pytest.raises(UnknownMetricError):
        EvaluationEngine(Scripted({}), {"made_up": 0.5})


def test_summary_numbers():
    app = Scripted({"aaa": "red", "bbb": "green"})
    engine = EvaluationEngine(app, {"answer_token_f1": 0.5})
    results = [engine.run_case(make("aaa", "red")), engine.run_case(make("bbb", "blue"))]
    summary = summarize(results)
    assert summary["metric_averages"]["answer_token_f1"] == 0.5
    assert summary["overall_score"] == 0.5
    assert summary["pass_rate"] == 0.5
    assert summary["avg_latency_ms"] == 10.0
    assert summary["total_tokens"] == 14


def test_summary_of_nothing():
    assert summarize([])["overall_score"] is None


def test_crashing_metric_keeps_the_other_scores(monkeypatch):
    from evaluation import registry

    @registry.register_metric("test_only_crasher", "always fails", 0.5)
    def crasher(case, resp):
        raise RuntimeError("judge exploded")

    try:
        app = Scripted({"qqq": "red"})
        result = EvaluationEngine(app, {"answer_token_f1": 0.5, "test_only_crasher": 0.5}).run_case(make("qqq", "red"))
    finally:
        registry._REGISTRY.pop("test_only_crasher")
    assert result.status == "error"
    assert "judge exploded" in result.error
    assert result.scores == {"answer_token_f1": 1.0}          # the good score survives
    assert result.reasons["test_only_crasher"].startswith("metric error")
    assert result.actual_answer == "red"
