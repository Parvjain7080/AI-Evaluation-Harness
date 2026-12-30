"""Cheap, deterministic metrics that need no model.

They are lexical: they compare words, not meaning. A correct answer phrased very differently
can score low. Phase 3 adds DeepEval and RAGAS metrics that judge meaning with an LLM.
"""
import string
from collections import Counter

from backend.schemas.cases import CaseIn
from connectors.base import AppResponse
from evaluation.registry import MetricResult, register_metric

_ARTICLES = {"a", "an", "the"}
_REFUSALS = (
    "does not contain", "not enough information", "don't know", "do not know", "cannot answer",
    "can't answer", "no information", "unable to answer", "not mentioned", "not provided",
)


def _words(text: str) -> list[str]:
    cleaned = text.lower().translate(str.maketrans("", "", string.punctuation))
    return [w for w in cleaned.split() if w not in _ARTICLES]


@register_metric(
    "answer_token_f1",
    "Word overlap (F1) between the generated and the expected answer. Lexical, not semantic.",
    default_threshold=0.5,
    dimension="answer_correctness",
)
def answer_token_f1(case: CaseIn, resp: AppResponse) -> MetricResult | None:
    if not case.expected_answer.strip():
        return None
    expected, actual = _words(case.expected_answer), _words(resp.answer)
    common = sum((Counter(expected) & Counter(actual)).values())
    if common == 0:
        return MetricResult(0.0, "no words in common with the expected answer")
    precision, recall = common / len(actual), common / len(expected)
    return MetricResult(2 * precision * recall / (precision + recall), f"precision={precision:.2f}, recall={recall:.2f}")


@register_metric(
    "source_hit_rate",
    "Share of the expected source documents that appear among the retrieved sources.",
    default_threshold=1.0,
    dimension="retrieval_quality",
)
def source_hit_rate(case: CaseIn, resp: AppResponse) -> MetricResult | None:
    if not case.expected_sources:
        return None
    expected = set(case.expected_sources)
    found = expected & set(resp.retrieved_sources)
    missing = ", ".join(sorted(expected - found)) or "none"
    return MetricResult(len(found) / len(expected), f"missing sources: {missing}")


@register_metric(
    "abstains_when_unanswerable",
    "On unanswerable questions, 1.0 if the app says it can't answer, 0.0 if it answers anyway.",
    default_threshold=1.0,
    dimension="hallucination_resistance",
)
def abstains_when_unanswerable(case: CaseIn, resp: AppResponse) -> MetricResult | None:
    if case.category != "unanswerable":
        return None
    text = resp.answer.lower().replace("\u2019", "'")
    refused = any(phrase in text for phrase in _REFUSALS)
    return MetricResult(1.0 if refused else 0.0, "declined to answer" if refused else "answered an unanswerable question")
