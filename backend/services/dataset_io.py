"""Reading, validating and writing golden datasets (JSON / CSV)."""
import csv
import io
import json
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from backend.exceptions import DatasetValidationError
from backend.schemas.cases import CaseIn

ALLOWED_EXTENSIONS = {".json", ".csv"}
LIST_COLUMNS = ("expected_context", "retrieved_context", "expected_sources")
CSV_COLUMNS = [
    "case_id", "question", "expected_answer", "actual_answer",
    "expected_context", "retrieved_context", "expected_sources",
    "category", "metadata", "status",
]
MAX_REPORTED_ERRORS = 20


def _split_list(raw: str | None) -> list[str]:
    raw = (raw or "").strip()
    if not raw:
        return []
    if raw.startswith("["):
        try:
            return [str(item) for item in json.loads(raw)]
        except (json.JSONDecodeError, TypeError):
            pass
    return [part.strip() for part in raw.split("||") if part.strip()]


def _csv_row_to_dict(row: dict[str, str]) -> dict[str, Any]:
    data: dict[str, Any] = {k: (v or "").strip() for k, v in row.items() if k}
    for col in LIST_COLUMNS:
        data[col] = _split_list(data.get(col))
    raw_meta = data.get("metadata", "")
    data["metadata"] = json.loads(raw_meta) if raw_meta else {}
    for col in ("category", "status", "actual_answer"):
        if not data.get(col):
            data.pop(col, None)
    return data


def _read_json(text: str) -> list[dict]:
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise DatasetValidationError(f"File is not valid JSON: {exc}") from exc
    if isinstance(payload, dict):
        payload = payload.get("test_cases")
    if not isinstance(payload, list):
        raise DatasetValidationError(
            "JSON must be a list of test cases or an object with a 'test_cases' list."
        )
    return payload


def _read_csv(text: str) -> list[dict]:
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames or "case_id" not in reader.fieldnames or "question" not in reader.fieldnames:
        raise DatasetValidationError("CSV needs at least the columns: case_id, question.")
    rows = []
    for line_no, row in enumerate(reader, start=2):
        try:
            rows.append(_csv_row_to_dict(row))
        except json.JSONDecodeError:
            raise DatasetValidationError(f"Line {line_no}: 'metadata' is not valid JSON.")
    return rows


def validate_rows(rows: list[dict]) -> list[CaseIn]:
    if not rows:
        raise DatasetValidationError("The file contains no test cases.")

    cases: list[CaseIn] = []
    errors: list[str] = []
    seen: set[str] = set()

    for index, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            errors.append(f"Row {index}: expected an object, got {type(row).__name__}.")
            continue
        try:
            case = CaseIn.model_validate(row)
        except ValidationError as exc:
            for err in exc.errors():
                field = ".".join(str(p) for p in err["loc"])
                errors.append(f"Row {index} ({row.get('case_id', '?')}): {field} - {err['msg']}")
            continue
        if case.case_id in seen:
            errors.append(f"Row {index}: duplicate case_id '{case.case_id}'.")
            continue
        seen.add(case.case_id)
        cases.append(case)

    if errors:
        raise DatasetValidationError(
            f"{len(errors)} problem(s) found in the dataset.", errors[:MAX_REPORTED_ERRORS]
        )
    return cases


def parse_cases(filename: str, content: bytes, max_bytes: int) -> list[CaseIn]:
    suffix = Path(filename or "").suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise DatasetValidationError("Only .json and .csv files are supported.")
    if len(content) > max_bytes:
        raise DatasetValidationError(f"File is larger than the {max_bytes // (1024 * 1024)} MB limit.")
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DatasetValidationError("File must be UTF-8 encoded.") from exc

    rows = _read_json(text) if suffix == ".json" else _read_csv(text)
    return validate_rows(rows)


def cases_to_json(cases: list[CaseIn]) -> str:
    return json.dumps({"test_cases": [c.model_dump() for c in cases]}, indent=2, ensure_ascii=False)


def cases_to_csv(cases: list[CaseIn]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=CSV_COLUMNS)
    writer.writeheader()
    for case in cases:
        row = case.model_dump()
        for col in LIST_COLUMNS:
            row[col] = json.dumps(row[col], ensure_ascii=False)
        row["metadata"] = json.dumps(row["metadata"], ensure_ascii=False)
        row["actual_answer"] = row["actual_answer"] or ""
        writer.writerow({k: row[k] for k in CSV_COLUMNS})
    return buffer.getvalue()
