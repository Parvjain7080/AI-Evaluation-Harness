from datetime import datetime

from pydantic import BaseModel

from evaluation.regression import GateConfig


class GateOut(BaseModel):
    name: str
    config: GateConfig
    updated_at: datetime


class DeltaOut(BaseModel):
    name: str
    baseline: float | None
    candidate: float | None
    change: float | None


class CaseChangeOut(BaseModel):
    case_id: str
    category: str
    baseline_status: str
    candidate_status: str
    score_change: float | None


class ComparisonOut(BaseModel):
    baseline_run_id: int | None
    candidate_run_id: int | None
    baseline_label: str
    candidate_label: str
    overall: DeltaOut
    pass_rate: DeltaOut
    latency_ms: DeltaOut
    tokens: DeltaOut
    cost_usd: DeltaOut
    dimensions: list[DeltaOut]
    metrics: list[DeltaOut]
    compared_cases: int
    regressed_count: int
    fixed_count: int
    regressed_cases: list[CaseChangeOut]       # worst first, capped at 100
    fixed_cases: list[CaseChangeOut]
    warnings: list[str]
