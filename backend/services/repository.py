"""Database access for datasets and test cases."""
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.exceptions import ConflictError, NotFoundError
from backend.schemas.cases import CaseIn, CaseOut, CaseUpdate, DatasetOut
from database.models import Dataset, TestCaseRow


def row_to_case(row: TestCaseRow) -> CaseOut:
    return CaseOut(
        case_id=row.case_id,
        question=row.question,
        expected_answer=row.expected_answer,
        actual_answer=row.actual_answer,
        expected_context=row.expected_context or [],
        retrieved_context=row.retrieved_context or [],
        expected_sources=row.expected_sources or [],
        category=row.category,
        metadata=row.case_metadata or {},
        status=row.status,
    )


def _case_to_row(case: CaseIn) -> TestCaseRow:
    return TestCaseRow(
        case_id=case.case_id,
        question=case.question,
        expected_answer=case.expected_answer,
        actual_answer=case.actual_answer,
        expected_context=case.expected_context,
        retrieved_context=case.retrieved_context,
        expected_sources=case.expected_sources,
        category=case.category,
        case_metadata=case.metadata,
        status=case.status,
    )


# ---------- datasets ----------

def create_dataset(db: Session, name: str, version: str, description: str, cases: list[CaseIn]) -> Dataset:
    taken = db.scalar(select(Dataset.id).where(Dataset.name == name, Dataset.version == version))
    if taken:
        raise ConflictError(f"Dataset '{name}' version '{version}' already exists.")
    dataset = Dataset(name=name, version=version, description=description)
    dataset.test_cases = [_case_to_row(c) for c in cases]
    db.add(dataset)
    db.commit()
    db.refresh(dataset)
    return dataset


def get_dataset(db: Session, dataset_id: int) -> Dataset:
    dataset = db.get(Dataset, dataset_id)
    if dataset is None:
        raise NotFoundError(f"Dataset {dataset_id} not found.")
    return dataset


def _count_cases(db: Session, dataset_id: int) -> int:
    return db.scalar(select(func.count(TestCaseRow.id)).where(TestCaseRow.dataset_id == dataset_id)) or 0


def dataset_summary(db: Session, dataset: Dataset) -> DatasetOut:
    return DatasetOut(
        id=dataset.id, name=dataset.name, version=dataset.version,
        description=dataset.description, created_at=dataset.created_at,
        case_count=_count_cases(db, dataset.id),
    )


def list_datasets(db: Session) -> list[DatasetOut]:
    stmt = (
        select(Dataset, func.count(TestCaseRow.id))
        .outerjoin(TestCaseRow, TestCaseRow.dataset_id == Dataset.id)
        .group_by(Dataset.id)
        .order_by(Dataset.id)
    )
    return [
        DatasetOut(
            id=d.id, name=d.name, version=d.version, description=d.description,
            created_at=d.created_at, case_count=n,
        )
        for d, n in db.execute(stmt)
    ]


def delete_dataset(db: Session, dataset_id: int) -> None:
    db.delete(get_dataset(db, dataset_id))
    db.commit()


# ---------- test cases ----------

def list_cases(
    db: Session, dataset_id: int, category: str | None = None, status: str | None = None,
    limit: int = 50, offset: int = 0,
) -> tuple[int, list[TestCaseRow]]:
    get_dataset(db, dataset_id)
    stmt = select(TestCaseRow).where(TestCaseRow.dataset_id == dataset_id)
    if category:
        stmt = stmt.where(TestCaseRow.category == category)
    if status:
        stmt = stmt.where(TestCaseRow.status == status)
    total = db.scalar(select(func.count()).select_from(stmt.subquery())) or 0
    rows = db.scalars(stmt.order_by(TestCaseRow.id).limit(limit).offset(offset)).all()
    return total, list(rows)


def all_cases(db: Session, dataset_id: int) -> list[CaseOut]:
    get_dataset(db, dataset_id)
    rows = db.scalars(
        select(TestCaseRow).where(TestCaseRow.dataset_id == dataset_id).order_by(TestCaseRow.id)
    ).all()
    return [row_to_case(r) for r in rows]


def get_case(db: Session, dataset_id: int, case_id: str) -> TestCaseRow:
    row = db.scalar(
        select(TestCaseRow).where(TestCaseRow.dataset_id == dataset_id, TestCaseRow.case_id == case_id)
    )
    if row is None:
        raise NotFoundError(f"Test case '{case_id}' not found in dataset {dataset_id}.")
    return row


def add_case(db: Session, dataset_id: int, case: CaseIn) -> TestCaseRow:
    get_dataset(db, dataset_id)
    row = _case_to_row(case)
    row.dataset_id = dataset_id
    db.add(row)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise ConflictError(f"Test case '{case.case_id}' already exists in this dataset.")
    db.refresh(row)
    return row


def update_case(db: Session, dataset_id: int, case_id: str, changes: CaseUpdate) -> TestCaseRow:
    row = get_case(db, dataset_id, case_id)
    for field, value in changes.model_dump(exclude_unset=True).items():
        if value is None and field != "actual_answer":
            continue
        setattr(row, "case_metadata" if field == "metadata" else field, value)
    db.commit()
    db.refresh(row)
    return row


def delete_case(db: Session, dataset_id: int, case_id: str) -> None:
    db.delete(get_case(db, dataset_id, case_id))
    db.commit()
