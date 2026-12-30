from sqlalchemy import inspect, text

from database import models  # noqa: F401
from database.db import Base, add_missing_columns, make_engine


def test_old_run_table_is_upgraded_in_place():
    engine = make_engine("sqlite://")
    with engine.begin() as conn:       # the evaluation_runs table as Phase 2 created it
        conn.execute(text("""CREATE TABLE evaluation_runs (
            id INTEGER PRIMARY KEY, dataset_id INTEGER, dataset_name VARCHAR(120) NOT NULL, dataset_version VARCHAR(40) NOT NULL,
            app_name VARCHAR(100) NOT NULL, app_version VARCHAR(60) NOT NULL, model_name VARCHAR(100) NOT NULL,
            status VARCHAR(20) NOT NULL, config JSON NOT NULL, created_at DATETIME NOT NULL, started_at DATETIME, finished_at DATETIME,
            duration_s FLOAT, total_cases INTEGER NOT NULL, processed_cases INTEGER NOT NULL, passed_cases INTEGER NOT NULL,
            failed_cases INTEGER NOT NULL, error_cases INTEGER NOT NULL, overall_score FLOAT, summary JSON NOT NULL, error_message TEXT)"""))
        conn.execute(text("""INSERT INTO evaluation_runs VALUES (1, NULL, 'golden', '1.0', 'app', '1', 'm', 'completed', '{}',
            '2026-01-01', NULL, NULL, NULL, 5, 5, 3, 2, 0, 0.5, '{}', NULL)"""))

    added = add_missing_columns(engine)
    assert {"evaluation_runs.verdict", "evaluation_runs.verdict_details", "evaluation_runs.baseline_run_id",
            "evaluation_runs.is_baseline"} <= set(added)
    columns = {c["name"] for c in inspect(engine).get_columns("evaluation_runs")}
    assert {"verdict", "verdict_details", "baseline_run_id", "is_baseline"} <= columns
    with engine.connect() as conn:    # the old row survived, and the boolean got its default
        assert conn.execute(text("SELECT is_baseline, verdict FROM evaluation_runs WHERE id = 1")).one() == (0, None)


def test_upgrade_is_a_no_op_on_a_current_database():
    engine = make_engine("sqlite://")
    Base.metadata.create_all(engine)
    assert add_missing_columns(engine) == []
