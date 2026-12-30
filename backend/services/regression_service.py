"""Gates, baselines, run comparison and verdicts, on top of the database."""
import logging
from dataclasses import asdict
from datetime import datetime, timezone

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from backend.exceptions import InvalidRequestError, NotFoundError
from database.models import EvaluationResultRow, EvaluationRun, GateConfigRow
from evaluation.regression import (
    CaseData, Comparison, GateConfig, GateResult, RunData, compare_runs, evaluate_gate,
)

log = logging.getLogger("evalharness.regression")
DEFAULT_GATE = "default"
MAX_CASES_IN_COMPARISON = 100


# ---------- gates ----------

def get_gate(db: Session, name: str) -> GateConfigRow:
    row = db.scalar(select(GateConfigRow).where(GateConfigRow.name == name))
    if row is None and name == DEFAULT_GATE:
        row = GateConfigRow(name=DEFAULT_GATE, config=GateConfig().model_dump())
        db.add(row)
        db.commit()
        db.refresh(row)
    if row is None:
        raise NotFoundError(f"Gate '{name}' not found.")
    return row


def list_gates(db: Session) -> list[GateConfigRow]:
    get_gate(db, DEFAULT_GATE)
    return list(db.scalars(select(GateConfigRow).order_by(GateConfigRow.name)))


def put_gate(db: Session, name: str, config: GateConfig) -> GateConfigRow:
    row = db.scalar(select(GateConfigRow).where(GateConfigRow.name == name))
    if row is None:
        row = GateConfigRow(name=name)
        db.add(row)
    row.config = config.model_dump()
    row.updated_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(row)
    return row


def delete_gate(db: Session, name: str) -> None:
    if name == DEFAULT_GATE:
        raise InvalidRequestError("The default gate can't be deleted; change it with PUT instead.")
    db.delete(get_gate(db, name))
    db.commit()


# ---------- run data ----------

def load_cases(db: Session, run_id: int) -> list[CaseData]:
    rows = db.execute(
        select(EvaluationResultRow.case_id, EvaluationResultRow.status, EvaluationResultRow.scores,
               EvaluationResultRow.category).where(EvaluationResultRow.run_id == run_id)
        .order_by(EvaluationResultRow.id)
    )
    return [CaseData(case_id=r.case_id, status=r.status, scores=r.scores or {}, category=r.category) for r in rows]


def run_data(run: EvaluationRun, cases: list[CaseData]) -> RunData:
    summary = run.summary or {}
    return RunData(
        run_id=run.id, label=f"{run.app_name} {run.app_version}",
        metric_averages=summary.get("metric_averages", {}), overall_score=run.overall_score,
        pass_rate=summary.get("pass_rate"), total_cases=run.total_cases, error_cases=run.error_cases,
        avg_latency_ms=summary.get("avg_latency_ms"), total_tokens=summary.get("total_tokens"),
        estimated_cost_usd=summary.get("estimated_cost_usd"), cases=cases,
        dataset=f"{run.dataset_name} v{run.dataset_version}", judge_model=(run.config or {}).get("judge_model"),
    )


def _get_run(db: Session, run_id: int) -> EvaluationRun:
    run = db.get(EvaluationRun, run_id)
    if run is None:
        raise NotFoundError(f"Run {run_id} not found.")
    return run


def _completed(db: Session, run_id: int) -> EvaluationRun:
    run = _get_run(db, run_id)
    if run.status != "completed":
        raise InvalidRequestError(f"Run {run_id} is '{run.status}'; only completed runs can be used here.")
    return run


# ---------- baselines ----------

def find_baseline(db: Session, app_name: str, dataset_name: str, dataset_version: str,
                  exclude_run_id: int | None = None) -> EvaluationRun | None:
    stmt = select(EvaluationRun).where(
        EvaluationRun.is_baseline.is_(True), EvaluationRun.status == "completed",
        EvaluationRun.app_name == app_name, EvaluationRun.dataset_name == dataset_name,
        EvaluationRun.dataset_version == dataset_version,
    ).order_by(EvaluationRun.id.desc())
    if exclude_run_id is not None:
        stmt = stmt.where(EvaluationRun.id != exclude_run_id)
    return db.scalars(stmt).first()


def set_baseline(db: Session, run_id: int) -> EvaluationRun:
    """Flag a run as THE baseline for its app and dataset version; the previous one is unflagged."""
    run = _completed(db, run_id)
    db.execute(update(EvaluationRun).where(
        EvaluationRun.app_name == run.app_name, EvaluationRun.dataset_name == run.dataset_name,
        EvaluationRun.dataset_version == run.dataset_version,
    ).values(is_baseline=False))
    run.is_baseline = True
    db.commit()
    db.refresh(run)
    return run


def clear_baseline(db: Session, run_id: int) -> EvaluationRun:
    run = _get_run(db, run_id)
    run.is_baseline = False
    db.commit()
    db.refresh(run)
    return run


def resolve_baseline(db: Session, app_name: str, dataset_name: str, dataset_version: str,
                     baseline_run_id: int | None, use_baseline: bool) -> EvaluationRun | None:
    if baseline_run_id is not None:
        return _completed(db, baseline_run_id)
    if use_baseline:
        return find_baseline(db, app_name, dataset_name, dataset_version)
    return None


# ---------- verdicts ----------

def gate_config_of(run: EvaluationRun) -> GateConfig:
    stored = ((run.config or {}).get("gate") or {}).get("config") or {}
    return GateConfig.model_validate(stored)


def apply_verdict(db: Session, run: EvaluationRun, candidate_cases: list[CaseData],
                  baseline_run: EvaluationRun | None) -> GateResult:
    baseline = run_data(baseline_run, load_cases(db, baseline_run.id)) if baseline_run is not None else None
    result = evaluate_gate(run_data(run, candidate_cases), baseline, gate_config_of(run))
    run.verdict = result.verdict
    run.verdict_details = result.to_dict()
    run.baseline_run_id = baseline_run.id if baseline_run is not None else None
    log.info("run %s verdict: %s", run.id, result.verdict)
    return result


def evaluate_run(db: Session, run_id: int, gate_name: str | None, baseline_run_id: int | None) -> EvaluationRun:
    """Re-judge a finished run, optionally with a different gate or baseline."""
    run = _completed(db, run_id)
    config = dict(run.config or {})
    if gate_name:
        row = get_gate(db, gate_name)
        config["gate"] = {"name": row.name, "config": row.config}
        run.config = config
    if baseline_run_id is not None:
        if baseline_run_id == run_id:
            raise InvalidRequestError("A run can't be its own baseline.")
        baseline_run = _completed(db, baseline_run_id)
    else:
        baseline_run = db.get(EvaluationRun, run.baseline_run_id) if run.baseline_run_id else None
    apply_verdict(db, run, load_cases(db, run.id), baseline_run)
    db.commit()
    db.refresh(run)
    return run


# ---------- comparison ----------

def comparison_payload(comparison: Comparison) -> dict:
    """The comparison as the API and the reports show it: counts plus the worst cases, capped."""
    payload = asdict(comparison)
    payload["regressed_count"] = len(comparison.regressed_cases)
    payload["fixed_count"] = len(comparison.fixed_cases)
    payload["regressed_cases"] = payload["regressed_cases"][:MAX_CASES_IN_COMPARISON]
    payload["fixed_cases"] = payload["fixed_cases"][:MAX_CASES_IN_COMPARISON]
    return payload


def compare(db: Session, baseline_id: int, candidate_id: int) -> tuple[Comparison, dict]:
    baseline, candidate = _completed(db, baseline_id), _completed(db, candidate_id)
    comparison = compare_runs(run_data(baseline, load_cases(db, baseline.id)), run_data(candidate, load_cases(db, candidate.id)))
    return comparison, comparison_payload(comparison)
