import json
from collections import Counter

from backend.config import get_settings
from backend.schemas.cases import Category
from backend.services import dataset_io

MAX = 5 * 1024 * 1024


def load_golden():
    path = get_settings().golden_dataset_path
    return dataset_io.parse_cases(path.name, path.read_bytes(), MAX)


def test_golden_dataset_has_at_least_100_cases():
    assert len(load_golden()) >= 100


def test_golden_case_ids_are_unique():
    ids = [c.case_id for c in load_golden()]
    assert len(ids) == len(set(ids))


def test_every_category_is_covered():
    counts = Counter(c.category for c in load_golden())
    for category in Category:
        assert counts[category.value] > 0, f"no cases for {category.value}"


def test_rag_cases_have_context_and_sources():
    for case in load_golden():
        if case.category in ("rag_qa", "hallucination", "unanswerable", "retrieval_quality"):
            assert case.expected_context and case.expected_sources, case.case_id


def test_json_list_format_is_accepted():
    data = json.dumps([{"case_id": "a", "question": "What is two plus two?", "expected_answer": "4"}])
    cases = dataset_io.parse_cases("x.json", data.encode(), MAX)
    assert cases[0].category == "general_qa"
    assert cases[0].status == "pending"


def test_csv_round_trip_keeps_lists_and_metadata():
    original = load_golden()[:15]
    csv_text = dataset_io.cases_to_csv(original)
    reloaded = dataset_io.parse_cases("x.csv", csv_text.encode(), MAX)
    assert [c.model_dump() for c in reloaded] == [c.model_dump() for c in original]


def test_csv_accepts_double_pipe_lists():
    text = "case_id,question,expected_context\nc1,Why is the sky blue?,first passage||second passage\n"
    case = dataset_io.parse_cases("x.csv", text.encode(), MAX)[0]
    assert case.expected_context == ["first passage", "second passage"]
