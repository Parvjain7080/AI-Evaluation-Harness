from datetime import datetime
from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, HttpUrl

from backend.schemas.cases import Category


class MockConnectorConfig(BaseModel):
    type: Literal["mock"] = "mock"
    degraded: bool = False
    top_k: int = Field(2, ge=1, le=10)


class HttpConnectorConfig(BaseModel):
    type: Literal["http"] = "http"
    url: HttpUrl
    method: Literal["POST", "GET"] = "POST"
    # use "${ENV_NAME}" for secrets, e.g. {"Authorization": "Bearer ${MY_APP_TOKEN}"}
    headers: dict[str, str] = Field(default_factory=dict)
    request_template: dict[str, Any] = Field(default_factory=lambda: {"question": "{{question}}"})
    answer_path: str = "answer"
    context_path: str | None = None
    context_text_key: str = "text"
    sources_path: str | None = None
    prompt_tokens_path: str | None = None
    completion_tokens_path: str | None = None
    timeout_s: float = Field(30.0, gt=0, le=300)


class PythonConnectorConfig(BaseModel):
    type: Literal["python"] = "python"
    target: str = Field(pattern=r"^[A-Za-z_][\w.]*:[A-Za-z_][\w.]*$", description="module.path:attribute")
    input_key: str | None = "question"
    answer_key: str = "answer"
    context_key: str = "context"
    sources_key: str = "sources"


ConnectorConfig = Annotated[
    Union[MockConnectorConfig, HttpConnectorConfig, PythonConnectorConfig],
    Field(discriminator="type"),
]


class RunRequest(BaseModel):
    dataset_id: int
    app_name: str = Field(min_length=1, max_length=100)
    app_version: str = Field("unversioned", max_length=60)
    model_name: str = Field("unknown", max_length=100)
    connector: ConnectorConfig
    metrics: list[str] | None = Field(
        None, description="Metric names (see GET /evaluation/metrics). Omit to run the lexical metrics only."
    )
    thresholds: dict[str, Annotated[float, Field(ge=0, le=1)]] = Field(default_factory=dict)
    categories: list[Category] | None = None
    limit_cases: int | None = Field(None, ge=1, description="Run only the first N cases (handy for smoke tests).")
    gate: str = Field("default", min_length=1, max_length=60, pattern=r"^[A-Za-z0-9_.\-]+$",
                      description="Name of the quality gate to judge this run with (see /gates).")
    baseline_run_id: int | None = Field(None, description="Compare against this run instead of the flagged baseline.")
    use_baseline: bool = Field(True, description="Look for a flagged baseline run when baseline_run_id is not given.")
    cost_per_1k_tokens: float | None = Field(None, ge=0, description="Used for the estimated cost, if you know it.")


class RunOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    dataset_id: int | None
    dataset_name: str
    dataset_version: str
    app_name: str
    app_version: str
    model_name: str
    status: str
    config: dict
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    duration_s: float | None
    total_cases: int
    processed_cases: int
    passed_cases: int
    failed_cases: int
    error_cases: int
    overall_score: float | None
    summary: dict
    error_message: str | None
    verdict: str | None
    verdict_details: dict | None
    baseline_run_id: int | None
    is_baseline: bool | None


class ResultOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    case_id: str
    category: str
    question: str
    expected_answer: str
    actual_answer: str | None
    retrieved_context: list[str]
    retrieved_sources: list[str]
    scores: dict[str, float]
    reasons: dict[str, str]
    status: str
    error: str | None
    latency_ms: float | None
    prompt_tokens: int | None
    completion_tokens: int | None


class ResultPage(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[ResultOut]


class MetricInfo(BaseModel):
    name: str
    description: str
    default_threshold: float
    kind: str                      # "lexical" or "llm"
    dimension: str | None
    available: bool                # False when the python packages it needs are not installed
    runs_by_default: bool


class JudgeStatusOut(BaseModel):
    base_url: str
    model: str
    reachable: bool
    model_available: bool
    available_models: list[str]
    message: str
