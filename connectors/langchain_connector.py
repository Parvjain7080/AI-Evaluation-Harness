"""Wraps anything with an .invoke() method: LangChain runnables, LangGraph graphs, your own classes.

Nothing here imports langchain, so the harness works without it installed.
"""
import importlib
import time
from typing import Any

from connectors.base import AppConnector, AppResponse, ConnectorError


def _text_of(item: Any) -> str:
    if isinstance(item, str):
        return item
    if hasattr(item, "page_content"):          # langchain Document
        return item.page_content
    if isinstance(item, dict):
        return str(item.get("text") or item.get("page_content") or "")
    return str(item)


def _source_of(item: Any) -> str | None:
    meta = getattr(item, "metadata", None)
    if meta is None and isinstance(item, dict):
        meta = item.get("metadata")
    meta = meta or {}
    found = meta.get("source") or meta.get("doc_id")
    return str(found) if found else None


class RunnableConnector(AppConnector):
    def __init__(
        self,
        runnable: Any,
        *,
        name: str = "runnable",
        input_key: str | None = "question",
        answer_key: str = "answer",
        context_key: str = "context",
        sources_key: str = "sources",
    ):
        """input_key=None sends the bare question string instead of a dict."""
        self.runnable = runnable
        self.name = name
        self.input_key = input_key
        self.answer_key = answer_key
        self.context_key = context_key
        self.sources_key = sources_key

    def ask(self, question: str) -> AppResponse:
        payload = question if self.input_key is None else {self.input_key: question}
        started = time.perf_counter()
        try:
            output = self.runnable.invoke(payload)
        except Exception as exc:
            raise ConnectorError(f"{type(exc).__name__}: {exc}") from exc
        latency_ms = (time.perf_counter() - started) * 1000
        return self._to_response(output, latency_ms)

    def _to_response(self, output: Any, latency_ms: float) -> AppResponse:
        context_items: list = []
        explicit_sources: list = []

        if isinstance(output, dict):
            raw = next((output[k] for k in (self.answer_key, "answer", "result", "output", "text") if k in output), None)
            context_items = list(output.get(self.context_key) or [])
            explicit_sources = list(output.get(self.sources_key) or [])
        else:
            raw = output
        if raw is None:
            raise ConnectorError("could not find an answer in the app's output")

        answer = raw if isinstance(raw, str) else getattr(raw, "content", None)
        if not isinstance(answer, str):
            raise ConnectorError(f"unsupported answer type {type(raw).__name__}")

        sources = [str(s) for s in explicit_sources] or [s for s in map(_source_of, context_items) if s]
        return AppResponse(
            answer=answer,
            retrieved_context=[_text_of(i) for i in context_items],
            retrieved_sources=sources,
            latency_ms=latency_ms,
        )


def load_target(target: str, **kwargs) -> AppConnector:
    """Load 'package.module:attribute'. The attribute may be a connector, a runnable or a factory."""
    module_name, _, attr = target.partition(":")
    try:
        obj = getattr(importlib.import_module(module_name), attr)
    except (ImportError, AttributeError) as exc:
        raise ConnectorError(f"cannot load '{target}': {exc}") from exc

    is_instance = isinstance(obj, AppConnector) or (hasattr(obj, "invoke") and not isinstance(obj, type))
    if not is_instance and callable(obj):
        obj = obj()           # a class or a zero-argument factory
    if isinstance(obj, AppConnector):
        return obj
    if hasattr(obj, "invoke"):
        return RunnableConnector(obj, name=attr, **kwargs)
    raise ConnectorError(f"'{target}' is not a connector, a runnable or a factory for one")
