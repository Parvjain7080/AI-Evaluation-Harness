"""Small helpers shared by the dashboard pages."""
import streamlit as st

from dashboard import api_client as api

CATEGORIES = ["general_qa", "rag_qa", "hallucination", "context_relevance",
              "factual_correctness", "retrieval_quality", "unanswerable"]
STATUS_ICON = {"passed": "✅", "failed": "❌", "error": "⚠️", "completed": "✅", "running": "⏳", "pending": "⏳"}


def require_api() -> None:
    """Stop the page with a clear message when the backend isn't running."""
    try:
        api.health()
    except api.ApiError as exc:
        st.error(exc.message)
        st.stop()


def show_error(exc: api.ApiError) -> None:
    st.error(exc.message)
    for detail in exc.details:
        st.caption(detail)


def verdict_text(run: dict | None) -> str:
    if not run or not run.get("verdict"):
        return "n/a"
    return "✅ PASSED" if run["verdict"] == "passed" else "❌ FAILED"


def show_verdict(run: dict) -> None:
    if run.get("verdict") == "passed":
        st.success("Quality gate: PASSED")
    elif run.get("verdict") == "failed":
        st.error("Quality gate: FAILED")
    else:
        st.info("This run has no quality gate verdict.")


def gate_checks_table(run: dict) -> list[dict]:
    checks = (run.get("verdict_details") or {}).get("checks", [])
    icon = {"passed": "✅", "failed": "❌", "skipped": "➖"}
    return [{"": icon.get(c["status"], ""), "check": c["name"], "detail": c["message"]} for c in checks]


def run_label(run: dict) -> str:
    return (f"#{run['id']} · {run['app_name']} {run['app_version']} · "
            f"{run['dataset_name']} v{run['dataset_version']} · {run['status']}")


def score(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"
