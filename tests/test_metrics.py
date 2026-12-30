import pytest

from backend.schemas.cases import CaseIn
from connectors.base import AppResponse
from evaluation import custom_metrics as cm
from evaluation.registry import get_metric, list_metrics, register_metric, UnknownMetricError


def case(**kw):
    base = {"case_id": "c", "question": "What is the capital of France?", "expected_answer": "Paris is the capital."}
    return CaseIn(**{**base, **kw})


def test_f1_perfect_and_zero():
    assert cm.answer_token_f1(case(), AppResponse(answer="Paris is the capital!")).score == pytest.approx(1.0)
    assert cm.answer_token_f1(case(), AppResponse(answer="Berlin")).score == 0.0


def test_f1_partial_overlap():
    res = cm.answer_token_f1(case(expected_answer="Paris is the capital of France"), AppResponse(answer="It is Paris"))
    assert 0.3 < res.score < 0.8


def test_f1_skipped_without_expected_answer():
    assert cm.answer_token_f1(case(expected_answer=""), AppResponse(answer="x")) is None


def test_source_hit_rate():
    c = case(expected_sources=["a", "b"])
    assert cm.source_hit_rate(c, AppResponse(answer="x", retrieved_sources=["a", "z"])).score == 0.5
    assert cm.source_hit_rate(case(), AppResponse(answer="x")) is None


def test_abstention_only_applies_to_unanswerable():
    resp = AppResponse(answer="The provided context does not contain enough information.")
    assert cm.abstains_when_unanswerable(case(category="rag_qa"), resp) is None
    assert cm.abstains_when_unanswerable(case(category="unanswerable"), resp).score == 1.0
    assert cm.abstains_when_unanswerable(case(category="unanswerable"), AppResponse(answer="It is 42.")).score == 0.0


def test_registry_lists_builtins_and_rejects_unknown():
    names = {m.name for m in list_metrics()}
    assert {"answer_token_f1", "source_hit_rate", "abstains_when_unanswerable"} <= names
    with pytest.raises(UnknownMetricError):
        get_metric("nope")


def test_custom_metric_registration_and_duplicates():
    @register_metric("test_only_length_ok", "answer is short", 0.5)
    def short(c, r):
        return None

    assert get_metric("test_only_length_ok").fn is short
    with pytest.raises(ValueError):
        register_metric("test_only_length_ok", "again")(short)
    with pytest.raises(ValueError):
        register_metric("bad_threshold", "x", 1.5)(short)
