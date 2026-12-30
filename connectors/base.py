"""The interface every tested application has to satisfy.

The evaluation engine only ever sees AppConnector and AppResponse, so the app under test
can be a LangChain chain, a LangGraph graph, a plain function or a remote HTTP service.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field


class ConnectorError(Exception):
    """The tested application could not be reached or returned something unusable."""


@dataclass
class AppResponse:
    answer: str
    retrieved_context: list[str] = field(default_factory=list)
    retrieved_sources: list[str] = field(default_factory=list)
    latency_ms: float = 0.0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class AppConnector(ABC):
    name: str = "app"

    @abstractmethod
    def ask(self, question: str) -> AppResponse:
        ...

    def close(self) -> None:
        """Release connections. Optional."""
