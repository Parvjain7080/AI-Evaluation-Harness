"""DeepEval metrics, judged by a local Ollama model.

deepeval is imported lazily, so the rest of the app works without it installed. Every metric here
asks the judge model several questions per test case, so a run is slow on a laptop: expect seconds
to minutes per case depending on the model. Use `limit_cases` on small runs first.

Scores are only as good as the judge. Small models (under about 7B parameters) often return
malformed JSON or wobble between runs; those cases show up as errors, not as silent zeros.
"""
import math
from functools import lru_cache

from backend.config import get_settings
from backend.schemas.cases import CaseIn
from connectors.base import AppResponse
from evaluation import judge
from evaluation.registry import MetricResult, register_metric

_REQUIRES = ("deepeval",)


@lru_cache(maxsize=4)
def _judge_model(base_url: str, model: str, timeout_s: float):
    from deepeval.models import DeepEvalBaseLLM

    chat = judge.OllamaChat(base_url, model, timeout_s)

    class OllamaJudge(DeepEvalBaseLLM):
        def load_model(self):
            return chat

        def generate(self, prompt: str, schema=None, **_kwargs):
            return chat.chat(prompt, schema)

        async def a_generate(self, prompt: str, schema=None, **_kwargs):
            return chat.chat(prompt, schema)

        def get_model_name(self):
            return f"ollama/{model}"

    return OllamaJudge(model)


judge.RESET_HOOKS.append(_judge_model.cache_clear)


def _model():
    s = get_settings()
    return _judge_model(s.ollama_base_url, s.judge_model, s.judge_timeout_s)


def _measure(metric, test_case) -> MetricResult:
    score = metric.measure(test_case, _show_indicator=False)
    if score is None or (isinstance(score, float) and math.isnan(score)):
        raise judge.JudgeError("DeepEval produced no score (the judge's output could not be parsed)")
    return MetricResult(float(score), (getattr(metric, "reason", None) or "")[:500])


def _case(case: CaseIn, resp: AppResponse, **extra):
    from deepeval.test_case import LLMTestCase
    return LLMTestCase(input=case.question, actual_output=resp.answer, **extra)


@register_metric(
    "deepeval_answer_relevancy",
    "DeepEval: share of statements in the answer that are relevant to the question. "
    "Inputs: question, answer. Judge-based; does not check factual correctness.",
    0.5, kind="llm", requires=_REQUIRES,
    dimension="answer_relevancy",
)
def deepeval_answer_relevancy(case: CaseIn, resp: AppResponse) -> MetricResult | None:
    from deepeval.metrics import AnswerRelevancyMetric
    metric = AnswerRelevancyMetric(model=_model(), async_mode=False, verbose_mode=False)
    return _measure(metric, _case(case, resp))


@register_metric(
    "deepeval_faithfulness",
    "DeepEval: share of claims in the answer that the retrieved context supports. "
    "Inputs: answer, retrieved context. Skipped when nothing was retrieved.",
    0.5, kind="llm", requires=_REQUIRES,
    dimension="faithfulness",
)
def deepeval_faithfulness(case: CaseIn, resp: AppResponse) -> MetricResult | None:
    if not resp.retrieved_context:
        return None
    from deepeval.metrics import FaithfulnessMetric
    metric = FaithfulnessMetric(model=_model(), async_mode=False, verbose_mode=False)
    return _measure(metric, _case(case, resp, retrieval_context=resp.retrieved_context))


@register_metric(
    "deepeval_contextual_precision",
    "DeepEval: whether the relevant retrieved chunks are ranked above irrelevant ones. "
    "Inputs: question, expected answer, retrieved context (order matters).",
    0.5, kind="llm", requires=_REQUIRES,
    dimension="retrieval_quality",
)
def deepeval_contextual_precision(case: CaseIn, resp: AppResponse) -> MetricResult | None:
    if not resp.retrieved_context or not case.expected_answer.strip():
        return None
    from deepeval.metrics import ContextualPrecisionMetric
    metric = ContextualPrecisionMetric(model=_model(), async_mode=False, verbose_mode=False)
    return _measure(metric, _case(case, resp, expected_output=case.expected_answer,
                                  retrieval_context=resp.retrieved_context))


@register_metric(
    "deepeval_contextual_recall",
    "DeepEval: how much of the expected answer can be found in the retrieved context. "
    "Inputs: expected answer, retrieved context.",
    0.5, kind="llm", requires=_REQUIRES,
    dimension="retrieval_quality",
)
def deepeval_contextual_recall(case: CaseIn, resp: AppResponse) -> MetricResult | None:
    if not resp.retrieved_context or not case.expected_answer.strip():
        return None
    from deepeval.metrics import ContextualRecallMetric
    metric = ContextualRecallMetric(model=_model(), async_mode=False, verbose_mode=False)
    return _measure(metric, _case(case, resp, expected_output=case.expected_answer,
                                  retrieval_context=resp.retrieved_context))


@register_metric(
    "deepeval_no_hallucination",
    "DeepEval hallucination check: 1.0 means the answer agrees with the reference context, lower means "
    "contradictions. Inputs: answer, the test case's expected_context. Skipped without expected_context. "
    "(deepeval 4.x scores this the same direction as every other metric; older releases inverted it.)",
    0.5, kind="llm", requires=_REQUIRES,
    dimension="hallucination_resistance",
)
def deepeval_no_hallucination(case: CaseIn, resp: AppResponse) -> MetricResult | None:
    if not case.expected_context:
        return None
    from deepeval.metrics import HallucinationMetric
    metric = HallucinationMetric(model=_model(), async_mode=False, verbose_mode=False)
    return _measure(metric, _case(case, resp, context=case.expected_context))


@register_metric(
    "deepeval_answer_correctness",
    "DeepEval GEval: a judge compares the answer with the expected answer for contradictions and "
    "missing key facts, ignoring wording. Inputs: question, answer, expected answer.",
    0.5, kind="llm", requires=_REQUIRES,
    dimension="answer_correctness",
)
def deepeval_answer_correctness(case: CaseIn, resp: AppResponse) -> MetricResult | None:
    if not case.expected_answer.strip():
        return None
    from deepeval.metrics import GEval
    try:
        from deepeval.test_case import SingleTurnParams as Params
    except ImportError:                              # older deepeval releases
        from deepeval.test_case import LLMTestCaseParams as Params
    metric = GEval(
        name="Correctness",
        criteria=(
            "Decide whether the actual output is factually consistent with the expected output. "
            "Penalise contradictions and missing key facts. Ignore differences in wording or length."
        ),
        evaluation_params=[Params.INPUT, Params.ACTUAL_OUTPUT, Params.EXPECTED_OUTPUT],
        model=_model(), async_mode=False, verbose_mode=False,
    )
    return _measure(metric, _case(case, resp, expected_output=case.expected_answer))
