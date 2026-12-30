import pytest

from evaluation.regression import (
    CaseData, GateConfig, RunData, compare_runs, evaluate_gate, rolled_up_scores,
)


def run(avgs=None, overall=0.8, pass_rate=0.8, total=10, errors=0, latency=10.0, tokens=1000, cost=None,
        cases=None, dataset="d v1", judge=None, run_id=1):
    return RunData(run_id, f"run{run_id}", avgs if avgs is not None else {"answer_token_f1": overall}, overall,
                   pass_rate, total, errors, latency, tokens, cost, cases or [], dataset, judge)


def failed_names(result):
    return {c.name for c in result.failed_checks}


# ---- roll-up ----

def test_metrics_roll_up_into_dimensions():
    scores = rolled_up_scores({"deepeval_faithfulness": 0.8, "ragas_faithfulness": 0.6,
                               "source_hit_rate": 1.0, "my_custom_metric": 0.5})
    assert scores == {"faithfulness": 0.7, "retrieval_quality": 1.0, "my_custom_metric": 0.5}


# ---- the example from the brief ----

def test_drop_from_92_to_71_fails():
    result = evaluate_gate(run(overall=0.71, run_id=2), run(overall=0.92), GateConfig())
    assert result.verdict == "failed"
    assert "overall_drop" in failed_names(result)


def test_no_change_passes():
    assert evaluate_gate(run(run_id=2), run(), GateConfig()).verdict == "passed"


# ---- tolerances ----

def test_drop_exactly_at_the_tolerance_is_allowed():
    result = evaluate_gate(run(overall=0.75, avgs={"answer_token_f1": 0.75}, run_id=2),
                           run(overall=0.80, avgs={"answer_token_f1": 0.80}), GateConfig(max_overall_drop=0.05))
    assert "overall_drop" not in failed_names(result)


def test_tolerance_is_configurable():
    cand, base = run(overall=0.70, avgs={"answer_token_f1": 0.70}, pass_rate=0.8, run_id=2), run(overall=0.80, avgs={"answer_token_f1": 0.80})
    assert evaluate_gate(cand, base, GateConfig()).verdict == "failed"
    lenient = GateConfig(max_overall_drop=0.2, max_score_drop=0.2)
    assert evaluate_gate(cand, base, lenient).verdict == "passed"


def test_each_dimension_is_checked_on_its_own():
    base = run(avgs={"deepeval_faithfulness": 0.9, "source_hit_rate": 0.9}, overall=0.9)
    cand = run(avgs={"deepeval_faithfulness": 0.9, "source_hit_rate": 0.6}, overall=0.9, run_id=2)
    assert failed_names(evaluate_gate(cand, base, GateConfig(max_overall_drop=1.0))) == {"score_drop:retrieval_quality"}


def test_null_switches_a_check_off():
    cand, base = run(overall=0.1, avgs={"answer_token_f1": 0.1}, pass_rate=0.1, run_id=2), run()
    off = GateConfig(max_overall_drop=None, max_score_drop=None, max_pass_rate_drop=None)
    assert evaluate_gate(cand, base, off).verdict == "passed"


# ---- latency / tokens / cost ----

def test_small_latency_changes_are_noise():
    result = evaluate_gate(run(latency=0.2, run_id=2), run(latency=0.05), GateConfig())     # 300% but 0.15 ms
    assert "latency_increase" not in failed_names(result)


def test_real_latency_regression_fails():
    result = evaluate_gate(run(latency=400.0, run_id=2), run(latency=100.0), GateConfig())
    assert "latency_increase" in failed_names(result)


def test_token_and_cost_increases_fail():
    result = evaluate_gate(run(tokens=2000, cost=0.02, run_id=2), run(tokens=1000, cost=0.01), GateConfig())
    assert {"token_increase", "cost_increase"} <= failed_names(result)


def test_missing_cost_is_skipped_not_failed():
    result = evaluate_gate(run(cost=None, run_id=2), run(cost=None), GateConfig())
    cost = next(c for c in result.checks if c.name == "cost_increase")
    assert cost.status == "skipped"


# ---- absolute limits ----

def test_without_a_baseline_only_absolute_checks_run():
    gate = GateConfig(min_overall_score=0.9)
    result = evaluate_gate(run(overall=0.8), None, gate)
    assert result.verdict == "failed" and failed_names(result) == {"min_overall_score"}
    assert any(c.name == "baseline" and c.status == "skipped" for c in result.checks)


def test_no_baseline_and_default_gate_passes():
    assert evaluate_gate(run(), None, GateConfig()).verdict == "passed"


def test_error_rate_limit():
    assert "error_rate" in failed_names(evaluate_gate(run(total=10, errors=3), None, GateConfig()))
    assert "error_rate" not in failed_names(evaluate_gate(run(total=10, errors=1), None, GateConfig()))


def test_min_scores_by_dimension_and_unknown_key():
    gate = GateConfig(min_scores={"faithfulness": 0.8, "retrieval_quality": 0.5})
    cand = run(avgs={"deepeval_faithfulness": 0.6, "source_hit_rate": 0.9})
    assert failed_names(evaluate_gate(cand, None, gate)) == {"min_score:faithfulness"}
    assert "min_score:nope" in failed_names(evaluate_gate(cand, None, GateConfig(min_scores={"nope": 0.5})))


def test_min_pass_rate():
    assert "min_pass_rate" in failed_names(evaluate_gate(run(pass_rate=0.4), None, GateConfig(min_pass_rate=0.5)))


def test_gate_config_validation():
    with pytest.raises(ValueError):
        GateConfig(min_scores={"x": 1.5})
    with pytest.raises(ValueError):
        GateConfig(max_overall_drop=2)


# ---- coverage ----

def test_dropping_a_metric_is_not_a_free_pass():
    base = run(avgs={"answer_token_f1": 0.8, "source_hit_rate": 0.9})
    cand = run(avgs={"answer_token_f1": 0.8}, run_id=2)
    assert "same_metrics" in failed_names(evaluate_gate(cand, base, GateConfig()))
    assert "same_metrics" not in failed_names(evaluate_gate(cand, base, GateConfig(require_same_metrics=False)))


# ---- per test case ----

def cases(**statuses):
    return [CaseData(k, s, {"answer_token_f1": 1.0 if s == "passed" else 0.0}, "rag_qa") for k, s in statuses.items()]


def test_regressed_and_fixed_cases():
    base = run(cases=cases(a="passed", b="passed", c="failed", d="passed"))
    cand = run(cases=cases(a="passed", b="failed", c="passed", e="passed"), run_id=2)
    comparison = compare_runs(base, cand)
    assert [c.case_id for c in comparison.regressed_cases] == ["b"]
    assert [c.case_id for c in comparison.fixed_cases] == ["c"]
    assert comparison.compared_cases == 3
    assert any("only 3 test cases" in w for w in comparison.warnings)


def test_max_regressed_cases_check():
    base = run(cases=cases(a="passed", b="passed"))
    cand = run(cases=cases(a="failed", b="failed"), run_id=2)
    assert "regressed_cases" in failed_names(evaluate_gate(cand, base, GateConfig(max_regressed_cases=1)))


def test_a_big_score_drop_counts_even_if_the_case_still_passes():
    base = run(cases=[CaseData("a", "passed", {"answer_token_f1": 1.0})])
    cand = run(cases=[CaseData("a", "passed", {"answer_token_f1": 0.6})], run_id=2)
    assert [c.case_id for c in compare_runs(base, cand).regressed_cases] == ["a"]


def test_warnings_for_different_datasets_and_judges():
    comparison = compare_runs(run(dataset="a v1", judge="m1"), run(dataset="a v2", judge="m2", run_id=2))
    text = " ".join(comparison.warnings)
    assert "different datasets" in text and "different judge models" in text
