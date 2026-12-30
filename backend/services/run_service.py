"""Creating, executing and querying evaluation runs."""
import logging
import re
import time
from datetime import datetime, timezone

from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from backend import metrics
from backend.config import get_settings
from backend.exceptions import InvalidRequestError, NotFoundError
from backend.schemas.cases import CaseIn
from backend.schemas.runs import (
    ConnectorConfig, HttpConnectorConfig, MockConnectorConfig, PythonConnectorConfig, RunRequest,
)
from backend.services import regression_service, repository
from connectors.api_connector import HttpConnector
from connectors.base import AppConnector, ConnectorError
from connectors.langchain_connector import load_target
from connectors.mock_connector import MockRAGConnector
from database.models import Dataset, EvaluationResultRow, EvaluationRun, TestCaseRow
from evaluation.engine import CaseResult, EvaluationEngine, summarize
from evaluation.regression import CaseData
from evaluation.judge import check_judge, package_installed
from evaluation.registry import UnknownMetricError, get_metric, list_metrics

log = logging.getLogger("evalharness.runs")
_ENV_REF = re.compile(r"\$\{[A-Za-z_][A-Za-z0-9_]*\}")
_AUTH_SCHEME = re.compile(r"[A-Za-z]*\s?")      # what may sit next to a ${REF}, e.g. "Bearer "


def _safe_to_store(value: str) -> bool:
    return bool(_ENV_REF.search(value)) and bool(_AUTH_SCHEME.fullmatch(_ENV_REF.sub("", value)))


def _now() -> datetime:
    return datetime.now(timezone.utc)


def build_connector(config: ConnectorConfig) -> AppConnector:
    settings = get_settings()
    if isinstance(config, MockConnectorConfig):
        return MockRAGConnector.from_file(settings.knowledge_base_path, top_k=config.top_k, degraded=config.degraded)
    if isinstance(config, HttpConnectorConfig):
        return HttpConnector(
            str(config.url), method=config.method, headers=config.headers,
            request_template=config.request_template, answer_path=config.answer_path,
            context_path=config.context_path, context_text_key=config.context_text_key,
            sources_path=config.sources_path, prompt_tokens_path=config.prompt_tokens_path,
            completion_tokens_path=config.completion_tokens_path, timeout_s=config.timeout_s,
        )
    if isinstance(config, PythonConnectorConfig):
        if not settings.allow_python_connectors:
            raise ConnectorError("python connectors are disabled (set EVAL_ALLOW_PYTHON_CONNECTORS=true to allow them)")
        return load_target(config.target, input_key=config.input_key, answer_key=config.answer_key,
                           context_key=config.context_key, sources_key=config.sources_key)
    raise ConnectorError("unsupported connector type")


def _redacted(config: ConnectorConfig) -> dict:
    """Config as stored in the database: literal header values are masked, ${ENV} references kept."""
    data = config.model_dump(mode="json")
    if "headers" in data:
        data["headers"] = {k: (v if _safe_to_store(v) else "***") for k, v in data["headers"].items()}
    return data


def _select_cases(db: Session, dataset_id: int, categories: list[str] | None, limit: int | None) -> list[CaseIn]:
    stmt = select(TestCaseRow).where(TestCaseRow.dataset_id == dataset_id)
    if categories:
        stmt = stmt.where(TestCaseRow.category.in_(categories))
    stmt = stmt.order_by(TestCaseRow.id)
    if limit:
        stmt = stmt.limit(limit)
    return [CaseIn.model_validate(repository.row_to_case(r).model_dump()) for r in db.scalars(stmt)]


def _preflight_llm_metrics(names: list[str]) -> None:
    """Fail the request up front if the judge can't work, instead of failing every test case."""
    llm_metrics = [get_metric(n) for n in names if get_metric(n).kind == "llm"]
    if not llm_metrics:
        return
    for metric in llm_metrics:
        missing = [pkg for pkg in metric.requires if not package_installed(pkg)]
        if missing:
            fix = "requirements-embeddings.txt" if "sentence_transformers" in missing else "requirements-eval.txt"
            raise InvalidRequestError(
                f"metric '{metric.name}' needs the python package(s): {', '.join(missing)}. "
                f"Run: pip install -r {fix}"
            )
    status = check_judge()
    if not (status.reachable and status.model_available):
        raise InvalidRequestError(status.message)


def create_run(db: Session, req: RunRequest) -> EvaluationRun:
    dataset: Dataset = repository.get_dataset(db, req.dataset_id)

    # with no explicit list, run the cheap lexical metrics; LLM-judged metrics must be asked for
    names = req.metrics or [m.name for m in list_metrics() if m.kind == "lexical"]
    try:
        defaults = {name: get_metric(name).default_threshold for name in names}
    except UnknownMetricError as exc:
        raise InvalidRequestError(str(exc.args[0])) from None
    _preflight_llm_metrics(names)
    stray = set(req.thresholds) - set(names)
    if stray:
        raise InvalidRequestError(f"thresholds given for metrics that are not selected: {', '.join(sorted(stray))}")
    thresholds = {**defaults, **req.thresholds}

    # build once now so a bad connector config is rejected before anything is stored
    try:
        build_connector(req.connector).close()
    except ConnectorError as exc:
        raise InvalidRequestError(f"connector problem: {exc}") from None

    categories = [c if isinstance(c, str) else c.value for c in req.categories] if req.categories else None
    total = len(_select_cases(db, dataset.id, categories, req.limit_cases))
    if total == 0:
        raise InvalidRequestError("no test cases match this request")

    # the gate is copied into the run, so editing the gate later doesn't rewrite history
    gate = regression_service.get_gate(db, req.gate)
    baseline = regression_service.resolve_baseline(
        db, req.app_name, dataset.name, dataset.version, req.baseline_run_id, req.use_baseline
    )
    uses_judge = any(get_metric(n).kind == "llm" for n in names)

    run = EvaluationRun(
        dataset_id=dataset.id, dataset_name=dataset.name, dataset_version=dataset.version,
        app_name=req.app_name, app_version=req.app_version, model_name=req.model_name,
        status="pending", total_cases=total, baseline_run_id=baseline.id if baseline else None,
        is_baseline=False,
        config={"connector": _redacted(req.connector), "metrics": names, "thresholds": thresholds,
                "categories": categories, "limit_cases": req.limit_cases,
                "gate": {"name": gate.name, "config": gate.config},
                "cost_per_1k_tokens": req.cost_per_1k_tokens,
                "judge_model": get_settings().judge_model if uses_judge else None},
    )
    db.add(run)
    db.commit()
    db.refresh(run)
    return run


def execute_run(run_id: int, connector_config: ConnectorConfig, session_factory: sessionmaker) -> None:
    """Runs in a background thread, with a session of its own."""
    started = time.perf_counter()
    connector: AppConnector | None = None
    with session_factory() as db:
        run = db.get(EvaluationRun, run_id)
        if run is None:
            return
        run.status, run.started_at = "running", _now()
        db.commit()
        metrics.RUNS_IN_PROGRESS.inc()
        log.info("run %s started (%s cases)", run_id, run.total_cases)

        results: list[CaseResult] = []
        try:
            if run.dataset_id is None:
                raise RuntimeError("the dataset was deleted before the run started")
            cfg = run.config
            cases = _select_cases(db, run.dataset_id, cfg.get("categories"), cfg.get("limit_cases"))
            connector = build_connector(connector_config)
            engine = EvaluationEngine(connector, cfg["thresholds"])

            for case in cases:
                result = engine.run_case(case)
                results.append(result)
                metrics.record_case(result.status)
                db.add(EvaluationResultRow(run_id=run_id, **result.__dict__))
                run.processed_cases = len(results)
                db.commit()

            summary = summarize(results)
            price = cfg.get("cost_per_1k_tokens")
            tokens = summary["total_tokens"]
            summary["estimated_cost_usd"] = round(tokens / 1000 * price, 6) if price is not None and tokens is not None else None
            run.summary = summary
            run.overall_score = summary["overall_score"]
            run.passed_cases = sum(r.status == "passed" for r in results)
            run.failed_cases = sum(r.status == "failed" for r in results)
            run.error_cases = sum(r.status == "error" for r in results)
            run.status = "completed"

            baseline_run = db.get(EvaluationRun, run.baseline_run_id) if run.baseline_run_id else None
            case_data = [CaseData(r.case_id, r.status, r.scores, r.category) for r in results]
            regression_service.apply_verdict(db, run, case_data, baseline_run)
        except Exception as exc:
            db.rollback()
            log.exception("run %s failed", run_id)
            run = db.get(EvaluationRun, run_id)
            run.status = "failed"
            run.error_message = f"{type(exc).__name__}: {exc}"[:1000]
            run.verdict = "failed"
            run.verdict_details = {"verdict": "failed", "checks": [
                {"name": "run_completed", "status": "failed", "message": f"the run crashed: {run.error_message}",
                 "actual": None, "limit": None}]}
        finally:
            if connector is not None:
                connector.close()
            run.finished_at = _now()
            run.duration_s = round(time.perf_counter() - started, 3)
            db.commit()
            metrics.RUNS_IN_PROGRESS.dec()
            metrics.record_run_finished(run.status, run.verdict, run.duration_s, run.overall_score,
                                        (run.summary or {}).get("pass_rate"))
        log.info("run %s finished: %s", run_id, run.status)


def mark_interrupted_runs(session_factory: sessionmaker) -> int:
    """Runs left 'pending' or 'running' by a server restart will never finish, so close them out."""
    with session_factory() as db:
        stale = db.scalars(select(EvaluationRun).where(EvaluationRun.status.in_(["pending", "running"]))).all()
        for run in stale:
            run.status = "failed"
            run.error_message = "interrupted by a server restart"
            run.finished_at = _now()
        db.commit()
        return len(stale)


def get_run(db: Session, run_id: int) -> EvaluationRun:
    run = db.get(EvaluationRun, run_id)
    if run is None:
        raise NotFoundError(f"Run {run_id} not found.")
    return run


def list_runs(db: Session, dataset_id: int | None = None) -> list[EvaluationRun]:
    stmt = select(EvaluationRun).order_by(EvaluationRun.id.desc())
    if dataset_id is not None:
        stmt = stmt.where(EvaluationRun.dataset_id == dataset_id)
    return list(db.scalars(stmt))


def list_results(db: Session, run_id: int, status: str | None, category: str | None,
                 limit: int, offset: int) -> tuple[int, list[EvaluationResultRow]]:
    get_run(db, run_id)
    stmt = select(EvaluationResultRow).where(EvaluationResultRow.run_id == run_id)
    if status:
        stmt = stmt.where(EvaluationResultRow.status == status)
    if category:
        stmt = stmt.where(EvaluationResultRow.category == category)
    total = db.scalar(select(func.count()).select_from(stmt.subquery())) or 0
    rows = db.scalars(stmt.order_by(EvaluationResultRow.id).limit(limit).offset(offset)).all()
    return total, list(rows)


def delete_run(db: Session, run_id: int) -> None:
    db.delete(get_run(db, run_id))
    db.commit()
