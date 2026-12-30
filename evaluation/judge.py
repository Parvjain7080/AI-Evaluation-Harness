"""Talking to the local Ollama server that acts as the LLM judge."""
import importlib.util
from collections.abc import Callable
from dataclasses import dataclass, field

import httpx
from pydantic import BaseModel, ValidationError

from backend.config import get_settings


class JudgeError(RuntimeError):
    """The judge model could not be reached or gave an unusable answer."""


# Tests point the judge at an in-process fake server through this transport.
_transport: httpx.BaseTransport | None = None
RESET_HOOKS: list[Callable[[], None]] = []      # metric modules register their cache_clear here


def set_test_transport(transport: httpx.BaseTransport | None) -> None:
    global _transport
    _transport = transport
    for hook in RESET_HOOKS:
        hook()


def http_client(timeout_s: float) -> httpx.Client:
    return httpx.Client(timeout=timeout_s, transport=_transport)


def package_installed(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


class OllamaChat:
    """Minimal client for Ollama's native /api/chat, with optional JSON-schema constrained output."""

    def __init__(self, base_url: str, model: str, timeout_s: float, temperature: float = 0.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self._client = http_client(timeout_s)

    def chat(self, prompt: str, schema: type[BaseModel] | None = None) -> str | BaseModel:
        body: dict = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {"temperature": self.temperature},
        }
        if schema is not None:
            body["format"] = schema.model_json_schema()
        try:
            reply = self._client.post(f"{self.base_url}/api/chat", json=body)
            reply.raise_for_status()
            content = reply.json()["message"]["content"]
        except httpx.TimeoutException:
            raise JudgeError("the judge model timed out (try a smaller model or a larger EVAL_JUDGE_TIMEOUT_S)") from None
        except httpx.HTTPStatusError as exc:
            raise JudgeError(f"Ollama returned HTTP {exc.response.status_code}") from None
        except httpx.HTTPError as exc:
            raise JudgeError(f"could not reach Ollama: {type(exc).__name__}") from None
        except (KeyError, ValueError):
            raise JudgeError("Ollama sent a reply in an unexpected format") from None

        if schema is None:
            return content
        try:
            return schema.model_validate_json(content)
        except ValidationError:
            return content          # DeepEval has its own JSON repair for this case

    def close(self) -> None:
        self._client.close()


@dataclass
class JudgeStatus:
    base_url: str
    model: str
    reachable: bool
    model_available: bool
    available_models: list[str] = field(default_factory=list)
    message: str = ""


def _model_present(wanted: str, installed: list[str]) -> bool:
    if wanted in installed:
        return True
    return ":" not in wanted and f"{wanted}:latest" in installed


def check_judge() -> JudgeStatus:
    s = get_settings()
    base = s.ollama_base_url.rstrip("/")
    try:
        with http_client(5.0) as client:
            reply = client.get(f"{base}/api/tags")
            reply.raise_for_status()
            installed = [m["name"] for m in reply.json().get("models", [])]
    except (httpx.HTTPError, ValueError, KeyError):
        return JudgeStatus(base, s.judge_model, False, False,
                           message=f"Ollama is not reachable at {base}. Start it (ollama serve) or fix EVAL_OLLAMA_BASE_URL.")
    if not _model_present(s.judge_model, installed):
        return JudgeStatus(base, s.judge_model, True, False, installed,
                           f"The judge model '{s.judge_model}' is not installed. Run: ollama pull {s.judge_model}")
    return JudgeStatus(base, s.judge_model, True, True, installed, "ready")
