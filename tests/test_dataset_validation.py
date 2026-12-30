import json

import pytest

from backend.exceptions import DatasetValidationError
from backend.services import dataset_io

MAX = 1024 * 1024


def parse(name, text, limit=MAX):
    return dataset_io.parse_cases(name, text.encode() if isinstance(text, str) else text, limit)


def test_rejects_unknown_extension():
    with pytest.raises(DatasetValidationError, match="Only .json and .csv"):
        parse("data.xlsx", "whatever")


def test_rejects_oversized_file():
    with pytest.raises(DatasetValidationError, match="larger than"):
        parse("data.json", "[" + " " * 2048 + "]", limit=1024)


def test_rejects_broken_json():
    with pytest.raises(DatasetValidationError, match="not valid JSON"):
        parse("data.json", "{oops")


def test_rejects_non_utf8():
    with pytest.raises(DatasetValidationError, match="UTF-8"):
        parse("data.json", b"\xff\xfe\x00bad")


def test_rejects_empty_dataset():
    with pytest.raises(DatasetValidationError, match="no test cases"):
        parse("data.json", "[]")


def test_reports_row_level_problems():
    rows = [
        {"case_id": "ok", "question": "A valid question?"},
        {"case_id": "bad id!", "question": "Has a bad id"},
        {"case_id": "short", "question": "hi", "category": "not_a_category"},
    ]
    with pytest.raises(DatasetValidationError) as exc:
        parse("data.json", json.dumps(rows))
    joined = " ".join(exc.value.details)
    assert "Row 2" in joined and "Row 3" in joined
    assert "category" in joined


def test_rejects_duplicate_ids():
    rows = [{"case_id": "x", "question": "First question"}, {"case_id": "x", "question": "Second question"}]
    with pytest.raises(DatasetValidationError, match="problem"):
        parse("data.json", json.dumps(rows))


def test_csv_requires_core_columns():
    with pytest.raises(DatasetValidationError, match="case_id, question"):
        parse("data.csv", "id,text\n1,hello\n")


def test_csv_bad_metadata_is_reported():
    with pytest.raises(DatasetValidationError, match="metadata"):
        parse("data.csv", "case_id,question,metadata\nc1,A fine question,{broken\n")
