"""Comparing two evaluation runs and deciding whether a run is allowed to ship (the quality gate).

Everything here works on plain data (RunData), not on database rows, so it is easy to test.
All quality scores are 0-1 and higher is better. Latency, tokens and cost are lower-is-better.
"""
from dataclasses import asdict, dataclass, field
from statistics import mean

from pydantic import BaseModel, Field, field_validator

from evaluation.registry import UnknownMetricError, get_metric

CASE_DROP = 0.2        # a single test case counts as regressed if its mean score falls by this much
EPS = 1e-9


class GateConfig(BaseModel):
    """Thresholds for a quality gate. A value of null switches that check off."""

    # absolute limits, checked on every run
    min_overall_score: float | None = Field(None, ge=0, le=1)
    min_pass_rate: float | None = Field(None, ge=0, le=1)
    min_scores: dict[str, float] = Field(default_factory=dict, description="dimension or metric name -> minimum average")
    max_error_rate: float | None = Field(0.10, ge=0, le=1)

    # tolerances against the baseline run, checked only when there is one
    max_overall_drop: float | None = Field(0.05, ge=0, le=1)
    max_score_drop: float | None = Field(0.10, ge=0, le=1, description="per dimension, absolute")
    max_pass_rate_drop: float | None = Field(0.10, ge=0, le=1)
    max_latency_increase_pct: float | None = Field(50.0, ge=0)
    min_latency_delta_ms: float = Field(50.0, ge=0, description="ignore latency changes smaller than this")
    max_token_increase_pct: float | None = Field(50.0, ge=0)
    max_cost_increase_pct: float | None = Field(50.0, ge=0)
    max_regressed_cases: int | None = Field(None, ge=0)
    require_same_metrics: bool = True

    @field_validator("min_scores")
    @classmethod
    def _scores_in_range(cls, value: dict[str, float]) -> dict[str, float]:
        for name, minimum in value.items():
            if not 0.0 <= minimum <= 1.0:
                raise ValueError(f"min_scores['{name}'] must be between 0 and 1")
        return value


@dataclass
class CaseData:
    case_id: str
    status: str
    scores: dict[str, float] = field(default_factory=dict)
    category: str = ""


@dataclass
class RunData:
    run_id: int | None
    label: str
    metric_averages: dict[str, float]
    overall_score: float | None
    pass_rate: float | None
    total_cases: int
    error_cases: int
    avg_latency_ms: float | None = None
    total_tokens: int | None = None
    estimated_cost_usd: float | None = None
    cases: list[CaseData] = field(default_factory=list)
    dataset: str = ""
    judge_model: str | None = None


@dataclass
class Delta:
    name: str
    baseline: float | None
    candidate: float | None
    change: float | None


@dataclass
class CaseChange:
    case_id: str
    category: str
    baseline_status: str
    candidate_status: str
    score_change: float | None


@dataclass
class Comparison:
    baseline_run_id: int | None
    candidate_run_id: int | None
    baseline_label: str
    candidate_label: str
    overall: Delta
    pass_rate: Delta
    latency_ms: Delta
    tokens: Delta
    cost_usd: Delta
    dimensions: list[Delta]
    metrics: list[Delta]
    compared_cases: int
    regressed_cases: list[CaseChange]
    fixed_cases: list[CaseChange]
    warnings: list[str]


@dataclass
class Check:
    name: str
    status: str                  # passed | failed | skipped
    message: str
    actual: float | None = None
    limit: float | None = None


@dataclass
class GateResult:
    verdict: str                 # passed | failed
    checks: list[Check]

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def failed_checks(self) -> list[Check]:
        return [c for c in self.checks if c.status == "failed"]


# ---------- scores ----------

def dimension_of(metric_name: str) -> str | None:
    try:
        return get_metric(metric_name).dimension
    except UnknownMetricError:
        return None


def rolled_up_scores(metric_averages: dict[str, float]) -> dict[str, float]:
    """Average the metrics that share a dimension; metrics without one keep their own name."""
    groups: dict[str, list[float]] = {}
    for name, value in metric_averages.items():
        groups.setdefault(dimension_of(name) or name, []).append(value)
    return {key: round(mean(values), 4) for key, values in groups.items()}


def _delta(name: str, baseline: float | None, candidate: float | None) -> Delta:
    change = round(candidate - baseline, 4) if baseline is not None and candidate is not None else None
    return Delta(name, baseline, candidate, change)


def _case_score_change(b: CaseData, c: CaseData) -> float | None:
    shared = set(b.scores) & set(c.scores)
    if not shared:
        return None
    return round(mean(c.scores[m] - b.scores[m] for m in shared), 4)


# ---------- comparison ----------

def compare_runs(baseline: RunData, candidate: RunData) -> Comparison:
    base_dims, cand_dims = rolled_up_scores(baseline.metric_averages), rolled_up_scores(candidate.metric_averages)
    dims = [_delta(k, base_dims.get(k), cand_dims.get(k)) for k in sorted(set(base_dims) | set(cand_dims))]
    metrics = [_delta(k, baseline.metric_averages.get(k), candidate.metric_averages.get(k))
               for k in sorted(set(baseline.metric_averages) | set(candidate.metric_averages))]

    base_cases = {c.case_id: c for c in baseline.cases}
    regressed: list[CaseChange] = []
    fixed: list[CaseChange] = []
    shared = 0
    for cand in candidate.cases:
        base = base_cases.get(cand.case_id)
        if base is None:
            continue
        shared += 1
        change = _case_score_change(base, cand)
        item = CaseChange(cand.case_id, cand.category or base.category, base.status, cand.status, change)
        if (base.status == "passed" and cand.status != "passed") or (change is not None and change <= -CASE_DROP + EPS):
            regressed.append(item)
        elif base.status != "passed" and cand.status == "passed":
            fixed.append(item)
    regressed.sort(key=lambda c: (c.score_change is None, c.score_change or 0.0))

    warnings: list[str] = []
    if baseline.dataset != candidate.dataset:
        warnings.append(f"different datasets: baseline used '{baseline.dataset}', candidate used '{candidate.dataset}'")
    if baseline.judge_model != candidate.judge_model:
        warnings.append(f"different judge models: '{baseline.judge_model}' vs '{candidate.judge_model}'; "
                        "LLM-judged scores are not directly comparable")
    if shared < min(len(baseline.cases), len(candidate.cases)):
        warnings.append(f"only {shared} test cases appear in both runs")

    return Comparison(
        baseline_run_id=baseline.run_id, candidate_run_id=candidate.run_id,
        baseline_label=baseline.label, candidate_label=candidate.label,
        overall=_delta("overall_score", baseline.overall_score, candidate.overall_score),
        pass_rate=_delta("pass_rate", baseline.pass_rate, candidate.pass_rate),
        latency_ms=_delta("avg_latency_ms", baseline.avg_latency_ms, candidate.avg_latency_ms),
        tokens=_delta("total_tokens", baseline.total_tokens, candidate.total_tokens),
        cost_usd=_delta("estimated_cost_usd", baseline.estimated_cost_usd, candidate.estimated_cost_usd),
        dimensions=dims, metrics=metrics, compared_cases=shared,
        regressed_cases=regressed, fixed_cases=fixed, warnings=warnings,
    )


# ---------- the gate ----------

def _fmt(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _increase_check(name: str, label: str, base: float | None, cand: float | None,
                    max_pct: float | None, min_delta: float = 0.0) -> Check:
    if max_pct is None:
        return Check(name, "skipped", f"{label} check is switched off")
    if base is None or cand is None or base <= 0:
        return Check(name, "skipped", f"{label} is not available in both runs")
    pct = (cand - base) / base * 100
    if pct > max_pct + EPS and (cand - base) > min_delta:
        return Check(name, "failed", f"{label} rose {pct:.0f}% ({_fmt(base, 1)} to {_fmt(cand, 1)}), limit {max_pct:.0f}%", pct, max_pct)
    return Check(name, "passed", f"{label} changed {pct:+.0f}% (limit {max_pct:.0f}%)", pct, max_pct)


def evaluate_gate(candidate: RunData, baseline: RunData | None, gate: GateConfig) -> GateResult:
    checks: list[Check] = []
    cand_dims = rolled_up_scores(candidate.metric_averages)

    # --- absolute limits ---
    if gate.max_error_rate is not None and candidate.total_cases > 0:
        rate = candidate.error_cases / candidate.total_cases
        ok = rate <= gate.max_error_rate + EPS
        checks.append(Check("error_rate", "passed" if ok else "failed",
                            f"{candidate.error_cases} of {candidate.total_cases} cases errored ({rate:.0%}), limit {gate.max_error_rate:.0%}",
                            rate, gate.max_error_rate))
    if gate.min_overall_score is not None:
        score = candidate.overall_score
        ok = score is not None and score >= gate.min_overall_score - EPS
        checks.append(Check("min_overall_score", "passed" if ok else "failed",
                            f"overall score {_fmt(score)}, minimum {gate.min_overall_score:.3f}", score, gate.min_overall_score))
    if gate.min_pass_rate is not None:
        rate = candidate.pass_rate
        ok = rate is not None and rate >= gate.min_pass_rate - EPS
        checks.append(Check("min_pass_rate", "passed" if ok else "failed",
                            f"pass rate {_fmt(rate)}, minimum {gate.min_pass_rate:.3f}", rate, gate.min_pass_rate))
    for key, minimum in sorted(gate.min_scores.items()):
        value = cand_dims.get(key, candidate.metric_averages.get(key))
        if value is None:
            checks.append(Check(f"min_score:{key}", "failed", f"'{key}' was not measured in this run", None, minimum))
        else:
            ok = value >= minimum - EPS
            checks.append(Check(f"min_score:{key}", "passed" if ok else "failed",
                                f"{key} {value:.3f}, minimum {minimum:.3f}", value, minimum))

    # --- regression against the baseline ---
    if baseline is None:
        checks.append(Check("baseline", "skipped", "no baseline run, regression checks were skipped"))
        failed = any(c.status == "failed" for c in checks)
        return GateResult("failed" if failed else "passed", checks)

    comparison = compare_runs(baseline, candidate)

    if gate.require_same_metrics:
        missing = sorted(set(baseline.metric_averages) - set(candidate.metric_averages))
        ok = not missing
        checks.append(Check("same_metrics", "passed" if ok else "failed",
                            "candidate ran every metric the baseline ran" if ok
                            else f"candidate did not run: {', '.join(missing)} (so those scores can't be compared)"))

    if gate.max_overall_drop is not None:
        d = comparison.overall
        if d.change is None:
            checks.append(Check("overall_drop", "skipped", "overall score is not available in both runs"))
        else:
            ok = -d.change <= gate.max_overall_drop + EPS
            checks.append(Check("overall_drop", "passed" if ok else "failed",
                                f"overall score {_fmt(d.baseline)} to {_fmt(d.candidate)} ({d.change:+.3f}), "
                                f"allowed drop {gate.max_overall_drop:.3f}", -d.change, gate.max_overall_drop))

    if gate.max_score_drop is not None:
        for d in comparison.dimensions:
            if d.change is None:
                continue
            ok = -d.change <= gate.max_score_drop + EPS
            checks.append(Check(f"score_drop:{d.name}", "passed" if ok else "failed",
                                f"{d.name} {_fmt(d.baseline)} to {_fmt(d.candidate)} ({d.change:+.3f}), "
                                f"allowed drop {gate.max_score_drop:.3f}", -d.change, gate.max_score_drop))

    if gate.max_pass_rate_drop is not None:
        d = comparison.pass_rate
        if d.change is not None:
            ok = -d.change <= gate.max_pass_rate_drop + EPS
            checks.append(Check("pass_rate_drop", "passed" if ok else "failed",
                                f"pass rate {_fmt(d.baseline)} to {_fmt(d.candidate)} ({d.change:+.3f}), "
                                f"allowed drop {gate.max_pass_rate_drop:.3f}", -d.change, gate.max_pass_rate_drop))

    checks.append(_increase_check("latency_increase", "average latency", baseline.avg_latency_ms,
                                  candidate.avg_latency_ms, gate.max_latency_increase_pct, gate.min_latency_delta_ms))
    checks.append(_increase_check("token_increase", "token usage", baseline.total_tokens,
                                  candidate.total_tokens, gate.max_token_increase_pct))
    checks.append(_increase_check("cost_increase", "estimated cost", baseline.estimated_cost_usd,
                                  candidate.estimated_cost_usd, gate.max_cost_increase_pct))

    if gate.max_regressed_cases is not None:
        count = len(comparison.regressed_cases)
        ok = count <= gate.max_regressed_cases
        checks.append(Check("regressed_cases", "passed" if ok else "failed",
                            f"{count} test cases got worse, allowed {gate.max_regressed_cases}", count, gate.max_regressed_cases))

    failed = any(c.status == "failed" for c in checks)
    return GateResult("failed" if failed else "passed", checks)
