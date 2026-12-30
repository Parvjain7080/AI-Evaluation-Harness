import pandas as pd
import streamlit as st

from dashboard import api_client as api, ui

st.title("Evaluation history")
ui.require_api()

runs = api.runs()
if not runs:
    st.info("No runs yet.")
    st.stop()

frame = pd.DataFrame([{
    "run": r["id"], "app": r["app_name"], "version": r["app_version"], "model": r["model_name"],
    "dataset": f"{r['dataset_name']} v{r['dataset_version']}", "status": r["status"], "verdict": r["verdict"] or "",
    "overall": r["overall_score"], "pass rate": (r["summary"] or {}).get("pass_rate"),
    "latency ms": (r["summary"] or {}).get("avg_latency_ms"), "duration s": r["duration_s"], "created": r["created_at"],
    "baseline": bool(r["is_baseline"]),
} for r in runs])

f1, f2, f3 = st.columns(3)
apps = f1.multiselect("App", sorted(frame["app"].unique()))
datasets = f2.multiselect("Dataset", sorted(frame["dataset"].unique()))
verdicts = f3.multiselect("Verdict", ["passed", "failed"])
view = frame
if apps:
    view = view[view["app"].isin(apps)]
if datasets:
    view = view[view["dataset"].isin(datasets)]
if verdicts:
    view = view[view["verdict"].isin(verdicts)]
st.dataframe(view, hide_index=True, width="stretch")

finished = view[view["status"] == "completed"].dropna(subset=["overall"])
if not finished.empty:
    st.subheader("Overall score over time")
    st.line_chart(finished.sort_values("run").set_index("run")["overall"])

    st.subheader("Model and version comparison")
    by_model = finished.groupby(["model", "app", "version"], as_index=False).agg(runs=("run", "count"), overall=("overall", "mean"), pass_rate=("pass rate", "mean"))
    st.dataframe(by_model, hide_index=True, width="stretch")
    st.bar_chart(by_model.assign(label=by_model["app"] + " " + by_model["version"]).set_index("label")["overall"])

    st.subheader("Dataset comparison")
    by_dataset = finished.groupby("dataset", as_index=False).agg(runs=("run", "count"), overall=("overall", "mean"), pass_rate=("pass rate", "mean"))
    st.dataframe(by_dataset, hide_index=True, width="stretch")
    st.caption("Scores from different dataset versions are not directly comparable.")

st.subheader("Reports and clean-up")
selected = st.selectbox("Run", runs, format_func=ui.run_label, key="history_run")
if selected["status"] in ("completed", "failed"):
    d1, d2, d3 = st.columns(3)
    for column, fmt, mime in ((d1, "html", "text/html"), (d2, "json", "application/json"), (d3, "csv", "text/csv")):
        column.download_button(f"Report ({fmt.upper()})", api.report(selected["id"], fmt), f"run-{selected['id']}-report.{fmt}", mime, key=f"hist_{fmt}")
else:
    st.caption("A report is available once the run has finished.")
confirm = st.checkbox(f"Yes, delete run #{selected['id']} and its results", key="confirm_run_delete")
if st.button("Delete run", disabled=not confirm):
    api.delete_run(selected["id"])
    st.success("Deleted. Reload the page to refresh the table.")
