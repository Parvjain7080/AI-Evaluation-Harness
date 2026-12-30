"""Run the evaluation suite for CI and fail the build when the quality gate fails.

    python -m scripts.ci_eval                       # evaluate, compare with ci/baseline.json, write reports/
    python -m scripts.ci_eval --update-baseline     # accept today's scores as the new baseline
    python -m scripts.ci_eval --connector http --url https://my-app.example/chat --answer-path data.answer

Exit status: 0 the gate passed, 1 the gate failed, 2 the evaluation could not be set up or run.
It uses a throw-away SQLite database, so it never touches your real one.
"""
import argparse
import json
import os
import re
import sys
import tempfile
from pathlib import Path

from pydantic import ValidationError
from sqlalchemy.orm import sessionmaker

from backend.config import get_settings
from backend.exceptions import AppError
from backend.schemas.runs import HttpConnectorConfig, MockConnectorConfig, RunRequest
from backend.services import dataset_io, regression_service, repository, report_service, run_service
from database import models  # noqa: F401  (registers the tables)
from database.db import Base, make_engine
from database.models import EvaluationRun
from evaluation.regression import CaseData, Check, GateConfig, RunData, compare_runs, evaluate_gate


class CiConfigError(Exception):
    """Something in the CI setup is wrong (bad file, missing option), as opposed to a failed gate."""


def _env(name: str, default: str | None = None) -> str | None:
    return os.environ.get(name) or default


def _parse(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", type=Path, help="JSON or CSV test cases (default: the golden dataset)")
    p.add_argument("--connector", choices=["mock", "mock-degraded", "http"], default=_env("EVAL_CI_CONNECTOR", "mock"))
    p.add_argument("--url", default=_env("EVAL_CI_APP_URL"), help="endpoint of the app to test (http connector)")
    p.add_argument("--method", choices=["POST", "GET"], default="POST")
    p.add_argument("--request-template", default=_env("EVAL_CI_REQUEST_TEMPLATE", '{"question": "{{question}}"}'))
    p.add_argument("--headers", default=_env("EVAL_CI_APP_HEADERS", "{}"), help='JSON; secrets as "${ENV_NAME}"')
    p.add_argument("--answer-path", default=_env("EVAL_CI_ANSWER_PATH", "answer"))
    p.add_argument("--context-path", default=_env("EVAL_CI_CONTEXT_PATH"))
    p.add_argument("--sources-path", default=_env("EVAL_CI_SOURCES_PATH"))
    p.add_argument("--timeout", type=float, default=30.0)
    p.add_argument("--metrics", default=_env("EVAL_CI_METRICS"), help="comma separated; default is the lexical metrics")
    p.add_argument("--app-name", default=_env("EVAL_CI_APP_NAME", "ci-app"))
    p.add_argument("--app-version", default=_env("EVAL_CI_APP_VERSION", "local"))
    p.add_argument("--gate", type=Path, default=Path("ci/gate.json"))
    p.add_argument("--baseline", type=Path, default=Path("ci/baseline.json"))
    p.add_argument("--require-baseline", action="store_true", help="fail when the baseline file is missing")
    p.add_argument("--update-baseline", action="store_true", help="write the baseline file from this run and exit")
    p.add_argument("--limit-cases", type=int, help="only the first N test cases (for quick checks)")
    p.add_argument("--out", type=Path, default=Path("reports"))
    args = p.parse_args(argv)
    if re.fullmatch(r"[0-9a-f]{40}", args.app_version):
        args.app_version = args.app_version[:7]          # a git commit hash, shortened
    return args


# ---------- inputs ----------

def _json_text(text: str, what: str):
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise CiConfigError(f"{what} is not valid JSON: {exc}") from exc


def load_gate(path: Path) -> GateConfig:
    if not path.exists():
        print(f"note: {path} not found, using the default gate")
        return GateConfig()
    try:
        return GateConfig.model_validate(_json_text(path.read_text(encoding="utf-8"), str(path)))
    except ValidationError as exc:
        raise CiConfigError(f"{path} is not a valid gate: {exc.errors()[0]['loc']}: {exc.errors()[0]['msg']}") from exc


def connector_config(args: argparse.Namespace) -> MockConnectorConfig | HttpConnectorConfig:
    if args.connector != "http":
        return MockConnectorConfig(degraded=args.connector == "mock-degraded")
    if not args.url:
        raise CiConfigError("--connector http needs --url (or the EVAL_CI_APP_URL variable)")
    try:
        return HttpConnectorConfig(
            url=args.url, method=args.method, request_template=_json_text(args.request_template, "--request-template"),
            headers=_json_text(args.headers, "--headers"), answer_path=args.answer_path, context_path=args.context_path,
            sources_path=args.sources_path, timeout_s=args.timeout,
        )
    except ValidationError as exc:
        raise CiConfigError(f"invalid http connector settings: {exc.errors()[0]['loc']}: {exc.errors()[0]['msg']}") from exc


def load_dataset(path: Path):
    if not path.exists():
        raise CiConfigError(f"dataset file {path} does not exist")
    raw = path.read_bytes()
    cases = dataset_io.parse_cases(path.name, raw, get_settings().max_upload_bytes)
    name, version = path.stem, "1"
    if path.suffix.lower() == ".json":
        meta = json.loads(raw.decode("utf-8-sig"))
        if isinstance(meta, dict):
            name, version = str(meta.get("name", name)), str(meta.get("version", version))
    return cases, name, version


# ---------- baseline file ----------

def baseline_to_dict(data: RunData, app_version: str) -> dict:
    return {
        "format_version": 1, "app_version": app_version, "dataset": data.dataset, "judge_model": data.judge_model,
        "metric_averages": data.metric_averages, "overall_score": data.overall_score, "pass_rate": data.pass_rate,
        "total_cases": data.total_cases, "error_cases": data.error_cases, "avg_latency_ms": data.avg_latency_ms,
        "total_tokens": data.total_tokens, "estimated_cost_usd": data.estimated_cost_usd,
        "cases": [{"case_id": c.case_id, "category": c.category, "status": c.status, "scores": c.scores} for c in data.cases],
    }


def load_baseline(path: Path) -> RunData:
    raw = _json_text(path.read_text(encoding="utf-8"), str(path))
    try:
        return RunData(
            run_id=None, label=f"baseline ({raw['app_version']})", metric_averages=raw["metric_averages"],
            overall_score=raw["overall_score"], pass_rate=raw["pass_rate"], total_cases=raw["total_cases"],
            error_cases=raw["error_cases"], avg_latency_ms=raw.get("avg_latency_ms"), total_tokens=raw.get("total_tokens"),
            estimated_cost_usd=raw.get("estimated_cost_usd"), dataset=raw["dataset"], judge_model=raw.get("judge_model"),
            cases=[CaseData(c["case_id"], c["status"], c["scores"], c.get("category", "")) for c in raw["cases"]],
        )
    except (KeyError, TypeError) as exc:
        raise CiConfigError(f"{path} is not a baseline file made by this tool (problem near {exc})") from exc


# ---------- output ----------

def summary_markdown(report: dict) -> str:
    run, cmp = report["run"], report.get("comparison")
    passed = run["verdict"] == "passed"
    lines = [
        f"## Evaluation quality gate: {'✅ PASSED' if passed else '❌ FAILED'}", "",
        f"`{run['app_name']}` @ `{run['app_version']}` on `{run['dataset_name']} v{run['dataset_version']}`: "
        f"{run['passed_cases']}/{run['total_cases']} cases passed, overall score "
        f"{'n/a' if run['overall_score'] is None else format(run['overall_score'], '.3f')}.", "",
    ]
    failed = [c for c in (report.get("gate") or {}).get("checks", []) if c["status"] == "failed"]
    if failed:
        lines += ["### Failed checks", ""] + [f"- **{c['name']}**: {c['message']}" for c in failed] + [""]
    if cmp:
        lines += ["### Against the baseline", "", "| measure | baseline | this run | change |", "|---|---|---|---|"]
        for d in [cmp["overall"], cmp["pass_rate"], *cmp["dimensions"]]:
            fmt = lambda v: "n/a" if v is None else f"{v:.3f}"  # noqa: E731
            change = "n/a" if d["change"] is None else f"{d['change']:+.3f}"
            lines.append(f"| {d['name']} | {fmt(d['baseline'])} | {fmt(d['candidate'])} | {change} |")
        lines += ["", f"{cmp['regressed_count']} test cases got worse, {cmp['fixed_count']} got fixed.", ""]
        for w in cmp["warnings"]:
            lines.append(f"> ⚠️ {w}")
        lines.append("")
    lines += ["### Suggestions", ""] + [f"- {r}" for r in report["recommendations"]] + [""]
    lines.append("The full HTML, JSON and CSV reports are in the `evaluation-reports` artifact of this workflow run.")
    return "\n".join(lines) + "\n"


def _write_reports(report: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for fmt in ("json", "csv", "html"):
        body, _ = report_service.render(report, fmt)
        (out / f"evaluation-report.{fmt}").write_text(body, encoding="utf-8", newline="")
    markdown = summary_markdown(report)
    (out / "summary.md").write_text(markdown, encoding="utf-8")
    step_summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if step_summary:
        with open(step_summary, "a", encoding="utf-8") as handle:
            handle.write(markdown)


# ---------- the run ----------

def _judge_and_report(db, run_id: int, baseline: RunData | None, gate: GateConfig, args: argparse.Namespace) -> int:
    run = db.get(EvaluationRun, run_id)
    candidate = regression_service.run_data(run, regression_service.load_cases(db, run_id))

    if args.update_baseline:
        if run.status != "completed":
            print(f"error: the run did not complete ({run.error_message}); baseline not written", file=sys.stderr)
            return 2
        args.baseline.parent.mkdir(parents=True, exist_ok=True)
        args.baseline.write_text(json.dumps(baseline_to_dict(candidate, args.app_version), indent=2) + "\n", encoding="utf-8")
        print(f"baseline written to {args.baseline}: {len(candidate.cases)} cases, overall score {candidate.overall_score}")
        print("commit this file; reviewers will see exactly which scores you chose to accept")
        return 0

    comparison = None
    if run.status == "completed":                      # a crashed run already carries its failed verdict
        result = evaluate_gate(candidate, baseline, gate)
        if baseline is None and args.require_baseline:
            result.checks = [c for c in result.checks if c.name != "baseline"]
            result.checks.append(Check("baseline", "failed", f"{args.baseline} does not exist; create it with --update-baseline"))
            result.verdict = "failed"
        if baseline is not None:
            comparison = regression_service.comparison_payload(compare_runs(baseline, candidate))
        run.verdict, run.verdict_details = result.verdict, result.to_dict()
        db.commit()

    report = report_service.build_run_report(db, run_id, comparison=comparison)
    _write_reports(report, args.out)

    print(f"{run.status}: {run.passed_cases}/{run.total_cases} cases passed, overall score {run.overall_score}")
    for check in (run.verdict_details or {}).get("checks", []):
        print(f"  [{check['status']:7s}] {check['name']}: {check['message']}")
    print(f"quality gate: {run.verdict.upper()}   (reports in {args.out}/)")
    return 0 if run.verdict == "passed" else 1


def main(argv: list[str] | None = None) -> int:
    args = _parse(argv)
    try:
        gate = load_gate(args.gate)
        connector = connector_config(args)
        baseline = load_baseline(args.baseline) if args.baseline.exists() and not args.update_baseline else None
        cases, dataset_name, dataset_version = load_dataset(args.dataset or get_settings().golden_dataset_path)
    except (CiConfigError, AppError) as exc:
        print(f"error: {getattr(exc, 'message', exc)}", file=sys.stderr)
        return 2

    metrics = [m.strip() for m in args.metrics.split(",") if m.strip()] if args.metrics else None
    with tempfile.TemporaryDirectory() as tmp:
        engine = make_engine(f"sqlite:///{Path(tmp, 'ci.db').as_posix()}")
        try:
            Base.metadata.create_all(engine)
            factory = sessionmaker(bind=engine, expire_on_commit=False)
            try:
                with factory() as db:
                    dataset = repository.create_dataset(db, dataset_name, dataset_version, "", cases)
                    regression_service.put_gate(db, "ci", gate)
                    request = RunRequest(
                        dataset_id=dataset.id, app_name=args.app_name, app_version=args.app_version, connector=connector,
                        metrics=metrics, gate="ci", use_baseline=False, limit_cases=args.limit_cases,
                    )
                    run_id = run_service.create_run(db, request).id
            except AppError as exc:
                print(f"error: {exc.message}", file=sys.stderr)
                return 2
            run_service.execute_run(run_id, request.connector, factory)
            with factory() as db:
                return _judge_and_report(db, run_id, baseline, gate, args)
        finally:
            engine.dispose()


if __name__ == "__main__":
    raise SystemExit(main())
