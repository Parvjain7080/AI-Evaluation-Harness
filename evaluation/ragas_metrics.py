"""RAGAS metrics, judged by a local Ollama model through its OpenAI-compatible endpoint.

ragas is imported lazily. Like the DeepEval metrics these make several judge calls per test case.
answer_relevancy also needs a local sentence-transformers embedding model (downloaded on first use).
"""
import math
from functools import lru_cache

from backend.config import get_settings
from backend.schemas.cases import CaseIn
from connectors.base import AppResponse
from evaluation import judge
from evaluation.registry import MetricResult, register_metric

_REQUIRES = ("ragas", "openai", "instructor")


@lru_cache(maxsize=4)
def _llm(base_url: str, model: str, timeout_s: float):
    import instructor
    from openai import OpenAI
    from ragas.llms import llm_factory

    client = OpenAI(
        base_url=f"{base_url.rstrip('/')}/v1", api_key="ollama",      # Ollama ignores the key
        timeout=timeout_s, max_retries=0, http_client=judge.http_client(timeout_s),
    )
    # JSON_SCHEMA mode makes Ollama constrain the output to the metric's schema
    return llm_factory(model, client=client, mode=instructor.Mode.JSON_SCHEMA, temperature=0)


@lru_cache(maxsize=2)
def _embeddings(model: str):
    from ragas.embeddings import HuggingFaceEmbeddings
    return HuggingFaceEmbeddings(model=model)


judge.RESET_HOOKS.extend([_llm.cache_clear, _embeddings.cache_clear])


def _llm_for_run():
    s = get_settings()
    return _llm(s.ollama_base_url, s.judge_model, s.judge_timeout_s)


def _to_result(result) -> MetricResult:
    value = result.value
    if value is None or (isinstance(value, float) and math.isnan(value)):
        raise judge.JudgeError("RAGAS produced no score (the judge's output could not be parsed)")
    return MetricResult(float(value), (getattr(result, "reason", None) or "")[:500])


@register_metric(
    "ragas_faithfulness",
    "RAGAS: share of claims in the answer that can be inferred from the retrieved context. "
    "Inputs: question, answer, retrieved context. Skipped when nothing was retrieved.",
    0.5, kind="llm", requires=_REQUIRES,
    dimension="faithfulness",
)
def ragas_faithfulness(case: CaseIn, resp: AppResponse) -> MetricResult | None:
    if not resp.retrieved_context:
        return None
    from ragas.metrics.collections import Faithfulness
    metric = Faithfulness(llm=_llm_for_run())
    return _to_result(metric.score(user_input=case.question, response=resp.answer,
                                   retrieved_contexts=resp.retrieved_context))


@register_metric(
    "ragas_context_precision",
    "RAGAS: whether the retrieved chunks are relevant, weighted towards chunks ranked early. "
    "Inputs: question, expected answer (reference), retrieved context.",
    0.5, kind="llm", requires=_REQUIRES,
    dimension="retrieval_quality",
)
def ragas_context_precision(case: CaseIn, resp: AppResponse) -> MetricResult | None:
    if not resp.retrieved_context or not case.expected_answer.strip():
        return None
    from ragas.metrics.collections import ContextPrecision
    metric = ContextPrecision(llm=_llm_for_run())
    return _to_result(metric.score(user_input=case.question, reference=case.expected_answer,
                                   retrieved_contexts=resp.retrieved_context))


@register_metric(
    "ragas_context_recall",
    "RAGAS: share of statements in the expected answer that the retrieved context supports. "
    "Inputs: question, expected answer (reference), retrieved context.",
    0.5, kind="llm", requires=_REQUIRES,
    dimension="retrieval_quality",
)
def ragas_context_recall(case: CaseIn, resp: AppResponse) -> MetricResult | None:
    if not resp.retrieved_context or not case.expected_answer.strip():
        return None
    from ragas.metrics.collections import ContextRecall
    metric = ContextRecall(llm=_llm_for_run())
    return _to_result(metric.score(user_input=case.question, retrieved_contexts=resp.retrieved_context,
                                   reference=case.expected_answer))


@register_metric(
    "ragas_factual_correctness",
    "RAGAS: breaks the answer and the expected answer into claims and scores how well they agree (F1). "
    "Inputs: answer, expected answer.",
    0.5, kind="llm", requires=_REQUIRES,
    dimension="answer_correctness",
)
def ragas_factual_correctness(case: CaseIn, resp: AppResponse) -> MetricResult | None:
    if not case.expected_answer.strip():
        return None
    from ragas.metrics.collections import FactualCorrectness
    metric = FactualCorrectness(llm=_llm_for_run())
    return _to_result(metric.score(response=resp.answer, reference=case.expected_answer))


@register_metric(
    "ragas_answer_relevancy",
    "RAGAS: the judge writes questions the answer could respond to; score is their embedding similarity "
    "to the real question. Inputs: question, answer. Needs sentence-transformers (local embeddings).",
    0.5, kind="llm", requires=_REQUIRES + ("sentence_transformers",),
    dimension="answer_relevancy",
)
def ragas_answer_relevancy(case: CaseIn, resp: AppResponse) -> MetricResult | None:
    from ragas.metrics.collections import AnswerRelevancy
    metric = AnswerRelevancy(llm=_llm_for_run(), embeddings=_embeddings(get_settings().embedding_model))
    return _to_result(metric.score(user_input=case.question, response=resp.answer))
