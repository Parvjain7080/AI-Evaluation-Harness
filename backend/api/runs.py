from fastapi import APIRouter, BackgroundTasks, Depends, Query
from sqlalchemy.orm import Session, sessionmaker

from backend.schemas.cases import Category
from backend.schemas.runs import JudgeStatusOut, MetricInfo, ResultOut, ResultPage, RunOut, RunRequest
from backend.services import run_service
from database.db import get_db, get_session_factory
from evaluation.judge import check_judge, package_installed
from evaluation.registry import list_metrics

router = APIRouter(tags=["evaluation"])


@router.get("/evaluation/metrics", response_model=list[MetricInfo])
def metric_catalog():
    return [
        MetricInfo(
            name=m.name, description=m.description, default_threshold=m.default_threshold, kind=m.kind,
            dimension=m.dimension,
            available=all(package_installed(pkg) for pkg in m.requires), runs_by_default=m.kind == "lexical",
        )
        for m in list_metrics()
    ]


@router.get("/evaluation/judge", response_model=JudgeStatusOut)
def judge_status():
    """Is the local Ollama judge reachable, and is the configured model installed?"""
    return JudgeStatusOut(**check_judge().__dict__)


@router.post("/runs", response_model=RunOut, status_code=202)
def start_run(
    req: RunRequest,
    background: BackgroundTasks,
    db: Session = Depends(get_db),
    session_factory: sessionmaker = Depends(get_session_factory),
):
    run = run_service.create_run(db, req)
    out = RunOut.model_validate(run)          # snapshot now: status is still "pending"
    background.add_task(run_service.execute_run, run.id, req.connector, session_factory)
    return out


@router.get("/runs", response_model=list[RunOut])
def list_runs(dataset_id: int | None = None, db: Session = Depends(get_db)):
    return run_service.list_runs(db, dataset_id)


@router.get("/runs/{run_id}", response_model=RunOut)
def get_run(run_id: int, db: Session = Depends(get_db)):
    return run_service.get_run(db, run_id)


@router.get("/runs/{run_id}/results", response_model=ResultPage)
def run_results(
    run_id: int,
    status: str | None = Query(None, pattern="^(passed|failed|error)$"),
    category: Category | None = None,
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
):
    total, rows = run_service.list_results(db, run_id, status, category.value if category else None, limit, offset)
    return ResultPage(total=total, limit=limit, offset=offset, items=[ResultOut.model_validate(r) for r in rows])


@router.delete("/runs/{run_id}", status_code=204)
def delete_run(run_id: int, db: Session = Depends(get_db)):
    run_service.delete_run(db, run_id)
