"""Everything the dashboard knows about the backend: plain HTTP calls to the FastAPI app."""
import os

import httpx


class ApiError(Exception):
    def __init__(self, message: str, status_code: int | None = None, details: list[str] | None = None):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.details = details or []


_client: httpx.Client | None = None


def base_url() -> str:
    return os.environ.get("EVAL_API_URL", "http://127.0.0.1:8000")


def set_client(client: httpx.Client | None) -> None:
    """Tests hand in a client wired straight to the app, so no server has to be running."""
    global _client
    _client = client


def _http() -> httpx.Client:
    global _client
    if _client is None:
        _client = httpx.Client(base_url=base_url(), timeout=60.0)
    return _client


def _problem(response: httpx.Response) -> ApiError:
    try:
        body = response.json()
    except ValueError:
        return ApiError(f"The API answered HTTP {response.status_code}.", response.status_code)
    detail = body.get("detail", "The request was rejected.")
    if isinstance(detail, list):       # FastAPI's own validation errors
        detail = "; ".join(f"{'.'.join(str(p) for p in e.get('loc', [])[1:])}: {e.get('msg')}" for e in detail)
    return ApiError(str(detail), response.status_code, body.get("errors") or [])


def _send(method: str, path: str, **kwargs) -> httpx.Response:
    try:
        response = _http().request(method, path, **kwargs)
    except httpx.TransportError:
        raise ApiError(f"Can't reach the API at {base_url()}. Start it with: python -m uvicorn backend.main:app") from None
    if response.status_code >= 400:
        raise _problem(response)
    return response


def _json(method: str, path: str, **kwargs):
    return _send(method, path, **kwargs).json()


# ---- system ----

def health() -> dict:
    return _json("GET", "/health")


def judge_status() -> dict:
    return _json("GET", "/evaluation/judge")


def metrics() -> list[dict]:
    return _json("GET", "/evaluation/metrics")


# ---- datasets and test cases ----

def datasets() -> list[dict]:
    return _json("GET", "/datasets")


def upload_dataset(name: str, version: str, description: str, filename: str, content: bytes) -> dict:
    return _json("POST", "/datasets/upload", data={"name": name, "version": version, "description": description},
                 files={"file": (filename, content)})


def delete_dataset(dataset_id: int) -> None:
    _send("DELETE", f"/datasets/{dataset_id}")


def export_dataset(dataset_id: int, fmt: str) -> bytes:
    return _send("GET", f"/datasets/{dataset_id}/export", params={"format": fmt}).content


def cases(dataset_id: int, category: str | None = None, limit: int = 50, offset: int = 0) -> dict:
    params = {"limit": limit, "offset": offset}
    if category:
        params["category"] = category
    return _json("GET", f"/datasets/{dataset_id}/cases", params=params)


def create_case(dataset_id: int, case: dict) -> dict:
    return _json("POST", f"/datasets/{dataset_id}/cases", json=case)


def update_case(dataset_id: int, case_id: str, changes: dict) -> dict:
    return _json("PUT", f"/datasets/{dataset_id}/cases/{case_id}", json=changes)


def delete_case(dataset_id: int, case_id: str) -> None:
    _send("DELETE", f"/datasets/{dataset_id}/cases/{case_id}")


# ---- runs ----

def start_run(payload: dict) -> dict:
    return _json("POST", "/runs", json=payload)


def runs(dataset_id: int | None = None) -> list[dict]:
    return _json("GET", "/runs", params={"dataset_id": dataset_id} if dataset_id is not None else None)


def run(run_id: int) -> dict:
    return _json("GET", f"/runs/{run_id}")


def delete_run(run_id: int) -> None:
    _send("DELETE", f"/runs/{run_id}")


def results(run_id: int, status: str | None = None, category: str | None = None) -> list[dict]:
    """All results of a run, fetched page by page."""
    items: list[dict] = []
    while True:
        params = {"limit": 500, "offset": len(items)}
        if status:
            params["status"] = status
        if category:
            params["category"] = category
        page = _json("GET", f"/runs/{run_id}/results", params=params)
        items.extend(page["items"])
        if not page["items"] or len(items) >= page["total"]:
            return items


def report(run_id: int, fmt: str) -> bytes:
    return _send("GET", f"/runs/{run_id}/report", params={"format": fmt}).content


# ---- gates, baselines, comparison ----

def gates() -> list[dict]:
    return _json("GET", "/gates")


def put_gate(name: str, config: dict) -> dict:
    return _json("PUT", f"/gates/{name}", json=config)


def set_baseline(run_id: int) -> dict:
    return _json("POST", f"/runs/{run_id}/baseline")


def clear_baseline(run_id: int) -> dict:
    return _json("DELETE", f"/runs/{run_id}/baseline")


def evaluate(run_id: int, gate: str | None = None, baseline_run_id: int | None = None) -> dict:
    params = {k: v for k, v in {"gate": gate, "baseline_run_id": baseline_run_id}.items() if v is not None}
    return _json("POST", f"/runs/{run_id}/evaluate", params=params)


def compare(baseline_id: int, candidate_id: int) -> dict:
    return _json("GET", "/compare", params={"baseline_id": baseline_id, "candidate_id": candidate_id})
