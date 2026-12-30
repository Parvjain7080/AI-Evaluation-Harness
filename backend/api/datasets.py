from typing import Literal

from fastapi import APIRouter, Depends, File, Form, Query, Response, UploadFile, status
from sqlalchemy.orm import Session

from backend.config import get_settings
from backend.schemas.cases import CaseIn, CaseOut, CasePage, CaseUpdate, Category, DatasetOut, Status
from backend.services import dataset_io, repository
from database.db import get_db

router = APIRouter(prefix="/datasets", tags=["datasets"])


@router.get("", response_model=list[DatasetOut])
def list_datasets(db: Session = Depends(get_db)):
    return repository.list_datasets(db)


@router.post("/upload", response_model=DatasetOut, status_code=status.HTTP_201_CREATED)
async def upload_dataset(
    file: UploadFile = File(...),
    name: str = Form(..., min_length=1, max_length=120),
    version: str = Form("1.0", max_length=40),
    description: str = Form("", max_length=1000),
    db: Session = Depends(get_db),
):
    limit = get_settings().max_upload_bytes
    content = await file.read(limit + 1)  # read one extra byte so oversized files are detected
    cases = dataset_io.parse_cases(file.filename or "", content, limit)
    dataset = repository.create_dataset(db, name.strip(), version.strip(), description, cases)
    return repository.dataset_summary(db, dataset)


@router.get("/{dataset_id}", response_model=DatasetOut)
def get_dataset(dataset_id: int, db: Session = Depends(get_db)):
    return repository.dataset_summary(db, repository.get_dataset(db, dataset_id))


@router.delete("/{dataset_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_dataset(dataset_id: int, db: Session = Depends(get_db)):
    repository.delete_dataset(db, dataset_id)


@router.get("/{dataset_id}/export")
def export_dataset(dataset_id: int, format: Literal["json", "csv"] = "json", db: Session = Depends(get_db)):
    dataset = repository.get_dataset(db, dataset_id)
    cases = repository.all_cases(db, dataset_id)
    if format == "csv":
        body, media = dataset_io.cases_to_csv(cases), "text/csv"
    else:
        body, media = dataset_io.cases_to_json(cases), "application/json"
    filename = f"{dataset.name}_v{dataset.version}.{format}".replace(" ", "_")
    return Response(body, media_type=media, headers={"Content-Disposition": f'attachment; filename="{filename}"'})


@router.get("/{dataset_id}/cases", response_model=CasePage)
def list_cases(
    dataset_id: int,
    category: Category | None = None,
    status: Status | None = None,
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
):
    total, rows = repository.list_cases(
        db, dataset_id,
        category.value if category else None,
        status.value if status else None,
        limit, offset,
    )
    return CasePage(total=total, limit=limit, offset=offset, items=[repository.row_to_case(r) for r in rows])


@router.post("/{dataset_id}/cases", response_model=CaseOut, status_code=201)
def create_case(dataset_id: int, case: CaseIn, db: Session = Depends(get_db)):
    return repository.row_to_case(repository.add_case(db, dataset_id, case))


@router.get("/{dataset_id}/cases/{case_id}", response_model=CaseOut)
def read_case(dataset_id: int, case_id: str, db: Session = Depends(get_db)):
    return repository.row_to_case(repository.get_case(db, dataset_id, case_id))


@router.put("/{dataset_id}/cases/{case_id}", response_model=CaseOut)
def edit_case(dataset_id: int, case_id: str, changes: CaseUpdate, db: Session = Depends(get_db)):
    return repository.row_to_case(repository.update_case(db, dataset_id, case_id, changes))


@router.delete("/{dataset_id}/cases/{case_id}", status_code=204)
def remove_case(dataset_id: int, case_id: str, db: Session = Depends(get_db)):
    repository.delete_case(db, dataset_id, case_id)
