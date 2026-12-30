"""Assembles a run's report data from the database."""
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.exceptions import InvalidRequestError, NotFoundError
from backend.schemas.runs import ResultOut, RunOut
from backend.services import regression_service
from database.models import EvaluationResultRow, EvaluationRun
from evaluation.reports import RENDERERS, build_report


def build_run_report(db: Session, run_id: int, baseline_id: int | None = None, comparison: dict | None = None) -> dict:
    run = db.get(EvaluationRun, run_id)
    if run is None:
        raise NotFoundError(f"Run {run_id} not found.")
    if run.status in ("pending", "running"):
        raise InvalidRequestError(f"Run {run_id} is still {run.status}; wait for it to finish.")

    rows = db.scalars(select(EvaluationResultRow).where(EvaluationResultRow.run_id == run_id)
                      .order_by(EvaluationResultRow.id)).all()
    results = [ResultOut.model_validate(r).model_dump(mode="json") for r in rows]

    other_id = baseline_id if baseline_id is not None else run.baseline_run_id
    if comparison is None and other_id is not None and run.status == "completed" and db.get(EvaluationRun, other_id) is not None:
        _, comparison = regression_service.compare(db, other_id, run_id)
    return build_report(RunOut.model_validate(run).model_dump(mode="json"), results, comparison)


def render(report: dict, fmt: str) -> tuple[str, str]:
    renderer, media_type = RENDERERS[fmt]
    return renderer(report), media_type
