"""Write report files for a run, and optionally fail when the run didn't pass its quality gate.

    python -m scripts.report --run 5                      # json, csv and html into reports/
    python -m scripts.report --run 5 --format html --check
"""
import argparse
import sys
from pathlib import Path

from backend.exceptions import AppError
from backend.services import report_service
from database.db import SessionLocal, init_db

FORMATS = ("json", "csv", "html")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=int, required=True, help="run id")
    parser.add_argument("--format", choices=[*FORMATS, "all"], default="all")
    parser.add_argument("--out", type=Path, default=Path("reports"), help="output folder")
    parser.add_argument("--check", action="store_true", help="exit with status 1 if the run failed its quality gate")
    args = parser.parse_args(argv)

    init_db()
    with SessionLocal() as db:
        try:
            report = report_service.build_run_report(db, args.run)
        except AppError as exc:
            print(f"error: {exc.message}", file=sys.stderr)
            return 2

    args.out.mkdir(parents=True, exist_ok=True)
    for fmt in FORMATS if args.format == "all" else (args.format,):
        body, _ = report_service.render(report, fmt)
        path = args.out / f"run-{args.run}-report.{fmt}"
        path.write_text(body, encoding="utf-8", newline="")
        print(f"wrote {path}")

    verdict = report["run"].get("verdict")
    print(f"verdict: {verdict or 'none'}")
    if args.check and verdict != "passed":
        for check in (report.get("gate") or {}).get("checks", []):
            if check["status"] == "failed":
                print(f"  FAILED {check['name']}: {check['message']}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
