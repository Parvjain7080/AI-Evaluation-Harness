"""Loads data/golden_dataset.json into the database.  Run:  python -m scripts.load_golden"""
import json

from backend.config import get_settings
from backend.exceptions import ConflictError
from backend.services import dataset_io, repository
from database.db import SessionLocal, init_db


def main() -> None:
    settings = get_settings()
    raw = settings.golden_dataset_path.read_bytes()
    meta = json.loads(raw)
    cases = dataset_io.parse_cases(settings.golden_dataset_path.name, raw, settings.max_upload_bytes)

    init_db()
    with SessionLocal() as db:
        try:
            ds = repository.create_dataset(db, meta["name"], meta["version"], meta.get("description", ""), cases)
        except ConflictError as exc:
            print(exc.message)
            return
        print(f"Loaded dataset {ds.id} '{ds.name}' v{ds.version} with {len(cases)} test cases")


if __name__ == "__main__":
    main()
