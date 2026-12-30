"""Slow tests against a real Ollama server. Run with:  pytest -m integration"""
import pytest

pytest.importorskip("deepeval")
pytest.importorskip("ragas")

from backend.schemas.cases import CaseIn  # noqa: E402
from connectors.base import AppResponse  # noqa: E402
from evaluation.judge import check_judge  # noqa: E402
from evaluation.registry import get_metric  # noqa: E402

pytestmark = pytest.mark.integration

CASE = CaseIn(case_id="a", question="Who created Git?", expected_answer="Linus Torvalds created Git.")
GOOD = AppResponse(answer="Linus Torvalds created Git.", retrieved_context=["Git was created by Linus Torvalds in 2005."])
BAD = AppResponse(answer="Bill Gates created Git in 1990.", retrieved_context=["Git was created by Linus Torvalds in 2005."])


@pytest.fixture(autouse=True)
def need_ollama():
    status = check_judge()
    if not (status.reachable and status.model_available):
        pytest.skip(status.message)


@pytest.mark.parametrize("name", ["deepeval_faithfulness", "ragas_faithfulness"])
def test_faithful_answer_scores_higher_than_a_made_up_one(name):
    metric = get_metric(name).fn
    assert metric(CASE, GOOD).score > metric(CASE, BAD).score
