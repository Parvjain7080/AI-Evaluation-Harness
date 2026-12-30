from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class Category(str, Enum):
    general_qa = "general_qa"
    rag_qa = "rag_qa"
    hallucination = "hallucination"
    context_relevance = "context_relevance"
    factual_correctness = "factual_correctness"
    retrieval_quality = "retrieval_quality"
    unanswerable = "unanswerable"


class Status(str, Enum):
    pending = "pending"
    passed = "passed"
    failed = "failed"
    error = "error"


CASE_ID_PATTERN = r"^[A-Za-z0-9_.\-]+$"


class CaseIn(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, use_enum_values=True)

    case_id: str = Field(min_length=1, max_length=64, pattern=CASE_ID_PATTERN)
    question: str = Field(min_length=3, max_length=4000)
    expected_answer: str = Field(default="", max_length=8000)
    actual_answer: str | None = Field(default=None, max_length=8000)
    expected_context: list[str] = Field(default_factory=list, max_length=50)
    retrieved_context: list[str] = Field(default_factory=list, max_length=50)
    expected_sources: list[str] = Field(default_factory=list, max_length=50)
    category: Category = Category.general_qa
    metadata: dict[str, Any] = Field(default_factory=dict)
    status: Status = Status.pending


class CaseUpdate(BaseModel):
    """Same fields as CaseIn, all optional. case_id can't be changed."""

    model_config = ConfigDict(str_strip_whitespace=True, use_enum_values=True)

    question: str | None = Field(default=None, min_length=3, max_length=4000)
    expected_answer: str | None = Field(default=None, max_length=8000)
    actual_answer: str | None = Field(default=None, max_length=8000)
    expected_context: list[str] | None = Field(default=None, max_length=50)
    retrieved_context: list[str] | None = Field(default=None, max_length=50)
    expected_sources: list[str] | None = Field(default=None, max_length=50)
    category: Category | None = None
    metadata: dict[str, Any] | None = None
    status: Status | None = None


class CaseOut(CaseIn):
    pass


class CasePage(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[CaseOut]


class DatasetOut(BaseModel):
    id: int
    name: str
    version: str
    description: str
    created_at: datetime
    case_count: int
