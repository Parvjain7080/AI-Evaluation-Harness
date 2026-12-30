"""The command CI runs. These tests exercise it the way the workflow does."""
import json
from pathlib import Path

import pytest

from scripts import ci_eval

ROOT = Path(__file__).resolve().parent.parent
GATE = {"min_overall_score": 0.2, "max_error_rate": 0.0, "max_overall_drop": 0.02, "max_score_drop": 0.05,
        "max_pass_rate_drop": 0.05, "max_regressed_cases": 2}


@pytest.fixture
def files(tmp_path):
    gate = tmp_path / "gate.json"
    gate.write_text(json.dumps(GATE), encoding="utf-8")
    return {"gate": gate, "baseline": tmp_path / "baseline.json", "out": tmp_path / "out", "tmp": tmp_path}


def run(files, *extra, baseline=True, limit="30"):
    argv = ["--gate", str(files["gate"]), "--out", str(files["out"]), "--limit-cases", limit, *extra]
    if baseline:
        argv += ["--baseline", str(files["baseline"])]
    return ci_eval.main(argv)


def make_baseline(files):
    assert run(files, "--update-baseline", "--app-version", "base") == 0


def test_the_baseline_file_is_created_and_complete(files, capsys):
    make_baseline(files)
    data = json.loads(files["baseline"].read_text(encoding="utf-8"))
    assert data["format_version"] == 1 and data["app_version"] == "base"
    assert len(data["cases"]) == 30 and data["dataset"] == "golden-qa v1.0"
    assert {"answer_token_f1", "source_hit_rate"} <= set(data["metric_averages"])     # the first 30 cases include no unanswerable ones
    assert "commit this file" in capsys.readouterr().out


def test_same_app_passes_and_writes_every_report(files):
    make_baseline(files)
    assert run(files, "--require-baseline") == 0
    assert {p.name for p in files["out"].iterdir()} == {
        "evaluation-report.json", "evaluation-report.csv", "evaluation-report.html", "summary.md"}
    assert "✅ PASSED" in (files["out"] / "summary.md").read_text(encoding="utf-8")
    assert "from the baseline file" in (files["out"] / "evaluation-report.html").read_text(encoding="utf-8")


def test_a_worse_app_fails_the_gate(files, capsys):
    make_baseline(files)
    assert run(files, "--connector", "mock-degraded", "--require-baseline") == 1
    out = capsys.readouterr().out
    assert "quality gate: FAILED" in out and "overall_drop" in out
    summary = (files["out"] / "summary.md").read_text(encoding="utf-8")
    assert "❌ FAILED" in summary and "### Failed checks" in summary and "### Against the baseline" in summary
    report = json.loads((files["out"] / "evaluation-report.json").read_text(encoding="utf-8"))
    assert report["run"]["verdict"] == "failed" and report["comparison"]["regressed_count"] > 0


def test_a_missing_baseline_depends_on_require_baseline(files):
    assert run(files, "--require-baseline") == 1
    report = json.loads((files["out"] / "evaluation-report.json").read_text(encoding="utf-8"))
    assert any(c["name"] == "baseline" and c["status"] == "failed" for c in report["gate"]["checks"])

    assert run(files) == 0                                              # without the flag: absolute checks only
    report = json.loads((files["out"] / "evaluation-report.json").read_text(encoding="utf-8"))
    assert any(c["name"] == "baseline" and c["status"] == "skipped" for c in report["gate"]["checks"])


def test_absolute_limits_apply_without_a_baseline(files):
    files["gate"].write_text(json.dumps({"min_overall_score": 0.99}), encoding="utf-8")
    assert run(files, baseline=False) == 1


def test_the_github_step_summary_is_appended(files, monkeypatch):
    summary = files["tmp"] / "step-summary.md"
    summary.write_text("earlier content\n", encoding="utf-8")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    make_baseline(files)
    run(files, "--require-baseline")
    text = summary.read_text(encoding="utf-8")
    assert text.startswith("earlier content") and "Evaluation quality gate" in text


@pytest.mark.parametrize("what", ["bad_gate_json", "bad_gate_value", "corrupt_baseline", "wrong_baseline", "no_dataset", "http_without_url"])
def test_setup_problems_exit_with_2(files, capsys, what):
    extra = []
    if what == "bad_gate_json":
        files["gate"].write_text("{nope", encoding="utf-8")
    elif what == "bad_gate_value":
        files["gate"].write_text('{"max_overall_drop": 7}', encoding="utf-8")
    elif what == "corrupt_baseline":
        files["baseline"].write_text("not json", encoding="utf-8")
    elif what == "wrong_baseline":
        files["baseline"].write_text('{"hello": 1}', encoding="utf-8")
    elif what == "no_dataset":
        extra = ["--dataset", str(files["tmp"] / "missing.json")]
    elif what == "http_without_url":
        extra = ["--connector", "http"]
    assert run(files, *extra) == 2
    assert capsys.readouterr().err.startswith("error:")


def test_an_unreachable_app_fails_the_gate_with_error_cases(files):
    code = run(files, "--connector", "http", "--url", "http://127.0.0.1:9/chat", "--timeout", "1", limit="3")
    assert code == 1
    report = json.loads((files["out"] / "evaluation-report.json").read_text(encoding="utf-8"))
    assert report["run"]["error_cases"] == 3


def test_llm_metrics_need_the_judge(files, no_ollama, monkeypatch, capsys):
    from backend.services import run_service
    monkeypatch.setattr(run_service, "package_installed", lambda name: True)
    assert run(files, "--metrics", "deepeval_faithfulness") == 2
    assert "Ollama is not reachable" in capsys.readouterr().err


def test_a_custom_csv_dataset(files):
    dataset = files["tmp"] / "mine.csv"
    dataset.write_text("case_id,question,expected_answer\nc1,Who created Git?,Linus Torvalds\nc2,What is Python?,A language\n", encoding="utf-8")
    assert run(files, "--dataset", str(dataset), "--update-baseline") == 0
    assert json.loads(files["baseline"].read_text(encoding="utf-8"))["dataset"] == "mine v1"


def test_a_git_commit_hash_is_shortened():
    args = ci_eval._parse(["--app-version", "0123456789abcdef0123456789abcdef01234567"])
    assert args.app_version == "0123456"


def test_the_committed_baseline_still_matches_the_code(tmp_path, capsys):
    """If this fails, the code changed the mock app's scores: review the change, then re-run --update-baseline."""
    code = ci_eval.main(["--gate", str(ROOT / "ci" / "gate.json"), "--baseline", str(ROOT / "ci" / "baseline.json"),
                         "--require-baseline", "--out", str(tmp_path)])
    assert code == 0, capsys.readouterr().out
