import pytest

from backend.exceptions import ConflictError, NotFoundError
from backend.schemas.cases import CaseIn, CaseUpdate
from backend.services import repository


def make_cases(n=3):
    return [CaseIn(case_id=f"c{i}", question=f"Question number {i}?", category="rag_qa") for i in range(n)]


def test_create_and_list_dataset(db):
    repository.create_dataset(db, "demo", "1.0", "", make_cases())
    summaries = repository.list_datasets(db)
    assert len(summaries) == 1
    assert summaries[0].case_count == 3


def test_same_name_and_version_conflicts(db):
    repository.create_dataset(db, "demo", "1.0", "", make_cases())
    with pytest.raises(ConflictError):
        repository.create_dataset(db, "demo", "1.0", "", make_cases())
    repository.create_dataset(db, "demo", "1.1", "", make_cases())


def test_deleting_dataset_removes_its_cases(db):
    ds = repository.create_dataset(db, "demo", "1.0", "", make_cases())
    repository.delete_dataset(db, ds.id)
    assert repository.list_datasets(db) == []
    with pytest.raises(NotFoundError):
        repository.get_dataset(db, ds.id)


def test_filter_and_paginate(db):
    cases = make_cases(5) + [CaseIn(case_id="h1", question="A hallucination probe?", category="hallucination")]
    ds = repository.create_dataset(db, "demo", "1.0", "", cases)
    total, rows = repository.list_cases(db, ds.id, category="hallucination")
    assert total == 1 and rows[0].case_id == "h1"
    total, rows = repository.list_cases(db, ds.id, limit=2, offset=4)
    assert total == 6 and len(rows) == 2


def test_update_only_touches_given_fields(db):
    ds = repository.create_dataset(db, "demo", "1.0", "", make_cases(1))
    repository.update_case(db, ds.id, "c0", CaseUpdate(expected_answer="new answer", metadata={"k": 1}))
    row = repository.get_case(db, ds.id, "c0")
    assert row.expected_answer == "new answer"
    assert row.case_metadata == {"k": 1}
    assert row.question == "Question number 0?"
    assert row.category == "rag_qa"
