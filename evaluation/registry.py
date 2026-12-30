"""Metric registry. Built-in and custom metrics are all plain functions registered by name."""
from collections.abc import Callable
from dataclasses import dataclass

from backend.schemas.cases import CaseIn
from connectors.base import AppResponse


@dataclass
class MetricResult:
    score: float
    reason: str = ""


# A metric returns None when it doesn't apply to a case (for example no expected sources).
MetricFn = Callable[[CaseIn, AppResponse], MetricResult | None]


@dataclass(frozen=True)
class Metric:
    name: str
    fn: MetricFn
    description: str
    default_threshold: float
    kind: str = "lexical"                 # "lexical" runs anywhere; "llm" needs the Ollama judge
    requires: tuple[str, ...] = ()        # python packages the metric imports lazily
    dimension: str | None = None          # quality dimension it rolls up into, for regression checks


class UnknownMetricError(KeyError):
    pass


_REGISTRY: dict[str, Metric] = {}


def register_metric(
    name: str,
    description: str,
    default_threshold: float = 0.5,
    *,
    kind: str = "lexical",
    requires: tuple[str, ...] = (),
    dimension: str | None = None,
):
    """Decorator:  @register_metric("my_metric", "what it measures", 0.7)"""
    def decorator(fn: MetricFn) -> MetricFn:
        if name in _REGISTRY:
            raise ValueError(f"a metric called '{name}' is already registered")
        if not 0.0 <= default_threshold <= 1.0:
            raise ValueError("default_threshold must be between 0 and 1")
        if kind not in ("lexical", "llm"):
            raise ValueError("kind must be 'lexical' or 'llm'")
        _REGISTRY[name] = Metric(name, fn, description, default_threshold, kind, requires, dimension)
        return fn
    return decorator


def get_metric(name: str) -> Metric:
    try:
        return _REGISTRY[name]
    except KeyError:
        raise UnknownMetricError(f"unknown metric '{name}'") from None


def list_metrics() -> list[Metric]:
    return list(_REGISTRY.values())
