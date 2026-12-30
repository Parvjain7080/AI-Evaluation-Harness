from typing import Literal

from fastapi import APIRouter, Depends, Query, Response
from sqlalchemy.orm import Session

from backend.schemas.regression import ComparisonOut, GateOut
from backend.schemas.runs import RunOut
from backend.services import regression_service, report_service
from database.db import get_db
from evaluation.regression import GateConfig

router = APIRouter(tags=["regression"])


def _gate_out(row) -> GateOut:
    return GateOut(name=row.name, config=GateConfig.model_validate(row.config), updated_at=row.updated_at)


# ---------- quality gates ----------

@router.get("/gates", response_model=list[GateOut])
def list_gates(db: Session = Depends(get_db)):
    return [_gate_out(r) for r in regression_service.list_gates(db)]


@router.get("/gates/{name}", response_model=GateOut)
def get_gate(name: str, db: Session = Depends(get_db)):
    return _gate_out(regression_service.get_gate(db, name))


@router.put("/gates/{name}", response_model=GateOut)
def put_gate(name: str, config: GateConfig, db: Session = Depends(get_db)):
    """Create or replace a gate. Runs started later copy it; existing runs keep the gate they used."""
    return _gate_out(regression_service.put_gate(db, name, config))


@router.delete("/gates/{name}", status_code=204)
def delete_gate(name: str, db: Session = Depends(get_db)):
    regression_service.delete_gate(db, name)


# ---------- baselines, verdicts, comparison ----------

@router.post("/runs/{run_id}/baseline", response_model=RunOut)
def mark_baseline(run_id: int, db: Session = Depends(get_db)):
    """Make this run the baseline that later runs of the same app and dataset version are compared with."""
    return regression_service.set_baseline(db, run_id)


@router.delete("/runs/{run_id}/baseline", response_model=RunOut)
def unmark_baseline(run_id: int, db: Session = Depends(get_db)):
    return regression_service.clear_baseline(db, run_id)


@router.post("/runs/{run_id}/evaluate", response_model=RunOut)
def re_evaluate(run_id: int, gate: str | None = None, baseline_run_id: int | None = None,
                db: Session = Depends(get_db)):
    """Judge a finished run again, optionally against another gate or baseline."""
    return regression_service.evaluate_run(db, run_id, gate, baseline_run_id)


@router.get("/compare", response_model=ComparisonOut)
def compare_runs(baseline_id: int, candidate_id: int, db: Session = Depends(get_db)):
    _, payload = regression_service.compare(db, baseline_id, candidate_id)
    return payload


# ---------- reports ----------

@router.get("/runs/{run_id}/report")
def download_report(
    run_id: int,
    format: Literal["json", "csv", "html"] = "html",
    baseline_id: int | None = Query(None, description="Compare with this run instead of the run's own baseline."),
    db: Session = Depends(get_db),
):
    report = report_service.build_run_report(db, run_id, baseline_id)
    body, media_type = report_service.render(report, format)
    return Response(body, media_type=media_type,
                    headers={"Content-Disposition": f'attachment; filename="run-{run_id}-report.{format}"'})
