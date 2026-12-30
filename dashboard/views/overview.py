import pandas as pd
import streamlit as st

from dashboard import api_client as api, ui

st.title("Overview")
ui.require_api()

datasets = api.datasets()
runs = api.runs()                                   # newest first
completed = [r for r in runs if r["status"] == "completed"]
latest = completed[0] if completed else None

c1, c2, c3, c4 = st.columns(4)
c1.metric("Test cases", sum(d["case_count"] for d in datasets), help=f"across {len(datasets)} dataset(s)")
c2.metric("Evaluation runs", len(runs))
c3.metric("Overall quality score", ui.score(latest["overall_score"]) if latest else "n/a")
c4.metric("Latest quality gate", ui.verdict_text(latest))

st.subheader("Latest evaluation")
if latest is None:
    st.info("No finished evaluation yet. Open **Run evaluation** to start one.")
else:
    st.caption(ui.run_label(latest))
    left, right = st.columns(2)
    left.metric("Pass rate", ui.score(latest["summary"].get("pass_rate")))
    left.metric("Passed / failed / errors", f"{latest['passed_cases']} / {latest['failed_cases']} / {latest['error_cases']}")
    right.metric("Average latency (ms)", ui.score(latest["summary"].get("avg_latency_ms"), 1))
    right.metric("Duration (s)", ui.score(latest["duration_s"], 1))
    failed = [c for c in ui.gate_checks_table(latest) if c[""] == "❌"]
    if failed:
        st.warning("Failed checks")
        st.dataframe(pd.DataFrame(failed), hide_index=True, width="stretch")

if len(completed) > 1:
    st.subheader("Overall score by run")
    trend = pd.DataFrame({"run": [f"#{r['id']}" for r in reversed(completed)],
                          "overall score": [r["overall_score"] for r in reversed(completed)]}).set_index("run")
    st.line_chart(trend)

with st.expander("LLM judge (Ollama)"):
    try:
        judge = api.judge_status()
        (st.success if judge["model_available"] else st.warning)(judge["message"])
        st.caption(f"{judge['base_url']} · model {judge['model']}")
    except api.ApiError as exc:
        ui.show_error(exc)
