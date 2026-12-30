"""Connector for any app that exposes an HTTP endpoint returning JSON."""
import os
import re
import time
from typing import Any

import httpx

from connectors.base import AppConnector, AppResponse, ConnectorError

_ENV_REF = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def extract_path(data: Any, path: str) -> Any:
    """Follow a dotted path such as 'choices.0.message.content' through dicts and lists."""
    current = data
    for part in path.split("."):
        try:
            current = current[int(part)] if isinstance(current, list) else current[part]
        except (KeyError, IndexError, ValueError, TypeError):
            raise ConnectorError(f"response has nothing at '{path}' (stopped at '{part}')") from None
    return current


def fill_template(template: Any, question: str) -> Any:
    if isinstance(template, str):
        return question if template == "{{question}}" else template.replace("{{question}}", question)
    if isinstance(template, dict):
        return {k: fill_template(v, question) for k, v in template.items()}
    if isinstance(template, list):
        return [fill_template(v, question) for v in template]
    return template


def resolve_env(headers: dict[str, str]) -> dict[str, str]:
    """Replace ${NAME} in header values with environment variables so secrets stay out of config."""
    def swap(value: str) -> str:
        def lookup(match: re.Match) -> str:
            name = match.group(1)
            if name not in os.environ:
                raise ConnectorError(f"environment variable {name} is not set")
            return os.environ[name]
        return _ENV_REF.sub(lookup, value)

    return {k: swap(v) for k, v in headers.items()}


class HttpConnector(AppConnector):
    def __init__(
        self,
        url: str,
        *,
        method: str = "POST",
        headers: dict[str, str] | None = None,
        request_template: dict | None = None,
        answer_path: str = "answer",
        context_path: str | None = None,
        context_text_key: str = "text",
        sources_path: str | None = None,
        prompt_tokens_path: str | None = None,
        completion_tokens_path: str | None = None,
        timeout_s: float = 30.0,
        transport: httpx.BaseTransport | None = None,
        name: str = "http-app",
    ):
        self.name = name
        self.url = url
        self.method = method.upper()
        self.request_template = request_template or {"question": "{{question}}"}
        self.answer_path = answer_path
        self.context_path = context_path
        self.context_text_key = context_text_key
        self.sources_path = sources_path
        self.prompt_tokens_path = prompt_tokens_path
        self.completion_tokens_path = completion_tokens_path
        self.timeout_s = timeout_s
        self._headers = resolve_env(headers or {})
        self._client = httpx.Client(timeout=timeout_s, transport=transport)

    def ask(self, question: str) -> AppResponse:
        payload = fill_template(self.request_template, question)
        started = time.perf_counter()
        try:
            if self.method == "GET":
                reply = self._client.get(self.url, params=payload, headers=self._headers)
            else:
                reply = self._client.post(self.url, json=payload, headers=self._headers)
            reply.raise_for_status()
            data = reply.json()
        except httpx.TimeoutException:
            raise ConnectorError(f"no response within {self.timeout_s}s") from None
        except httpx.HTTPStatusError as exc:
            raise ConnectorError(f"app returned HTTP {exc.response.status_code}") from None
        except httpx.HTTPError as exc:
            raise ConnectorError(f"could not reach the app: {type(exc).__name__}") from None
        except ValueError:
            raise ConnectorError("app did not return valid JSON") from None
        latency_ms = (time.perf_counter() - started) * 1000

        answer = extract_path(data, self.answer_path)
        context: list[str] = []
        if self.context_path:
            for item in extract_path(data, self.context_path):
                context.append(str(item.get(self.context_text_key, "")) if isinstance(item, dict) else str(item))
        sources = [str(s) for s in extract_path(data, self.sources_path)] if self.sources_path else []

        return AppResponse(
            answer=str(answer),
            retrieved_context=context,
            retrieved_sources=sources,
            latency_ms=latency_ms,
            prompt_tokens=self._optional_int(data, self.prompt_tokens_path),
            completion_tokens=self._optional_int(data, self.completion_tokens_path),
        )

    @staticmethod
    def _optional_int(data: Any, path: str | None) -> int | None:
        if not path:
            return None
        try:
            return int(extract_path(data, path))
        except (ConnectorError, TypeError, ValueError):
            return None

    def close(self) -> None:
        self._client.close()
