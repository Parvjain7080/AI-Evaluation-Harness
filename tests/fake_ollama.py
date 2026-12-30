"""An in-process stand-in for Ollama, used with httpx.MockTransport.

It answers /api/tags, /api/chat (native) and /v1/chat/completions (OpenAI style). When the
request carries a JSON schema it returns a made-up object that satisfies that schema, which is
enough to exercise the whole DeepEval / RAGAS pipeline without a model. The scores it produces
mean nothing; only the plumbing is being tested.
"""
import json

import httpx

from backend.config import get_settings

CALLS: list[dict] = []          # every request body the fake saw, for assertions


def _resolve(schema: dict, defs: dict) -> dict:
    while "$ref" in schema:
        schema = defs[schema["$ref"].split("/")[-1]]
    return schema


def sample(schema: dict, defs: dict | None = None, name: str = "", depth: int = 0):
    defs = defs if defs is not None else {**schema.get("$defs", {}), **schema.get("definitions", {})}
    schema = _resolve(schema, defs)
    if "enum" in schema:
        return schema["enum"][0]
    if "anyOf" in schema:
        options = [o for o in schema["anyOf"] if o.get("type") != "null"] or schema["anyOf"]
        return sample(options[0], defs, name, depth + 1)
    kind = schema.get("type")
    if kind == "object" or "properties" in schema:
        return {k: sample(v, defs, k, depth + 1) for k, v in schema.get("properties", {}).items()}
    if kind == "array":
        return [] if depth > 6 else [sample(schema.get("items", {}), defs, name, depth + 1)]
    if kind == "boolean":
        return True
    if kind in ("integer", "number"):
        return 1
    return "yes" if name == "verdict" else "x"


def handler(request: httpx.Request) -> httpx.Response:
    path = request.url.path
    if request.method == "GET" and path == "/api/tags":
        return httpx.Response(200, json={"models": [{"name": get_settings().judge_model}]})

    body = json.loads(request.content or b"{}")
    CALLS.append({"path": path, **body})

    if path == "/api/chat":
        schema = body.get("format")
        content = json.dumps(sample(schema)) if isinstance(schema, dict) else "plain text reply"
        return httpx.Response(200, json={"model": body.get("model"), "message": {"role": "assistant", "content": content}})

    if path == "/v1/chat/completions":
        fmt = body.get("response_format") or {}
        schema = (fmt.get("json_schema") or {}).get("schema")
        content = json.dumps(sample(schema)) if schema else "{}"
        return httpx.Response(200, json={
            "id": "chatcmpl-fake", "object": "chat.completion", "created": 0, "model": body.get("model"),
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        })
    return httpx.Response(404, json={"error": "not found"})


def transport() -> httpx.MockTransport:
    return httpx.MockTransport(handler)
