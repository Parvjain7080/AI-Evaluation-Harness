import pandas as pd
import streamlit as st

from dashboard import api_client as api, ui

st.title("Evaluation results")
ui.require_api()

runs = [r for r in api.runs() if r["status"] in ("completed", "failed")]
if not runs:
    st.info("No finished runs yet. Start one from **Run evaluation**.")
    st.stop()

wanted = st.session_state.get("selected_run_id")
index = next((i for i, r in enumerate(runs) if r["id"] == wanted), 0)
run = st.selectbox("Run", runs, index=index, format_func=ui.run_label)
catalog = {m["name"]: m for m in api.metrics()}

if run["status"] == "failed":
    st.error(f"This run crashed: {run['error_message']}")
ui.show_verdict(run)

summary = run["summary"] or {}
c1, c2, c3, c4 = st.columns(4)
c1.metric("Overall score", ui.score(run["overall_score"]))
c2.metric("Pass rate", ui.score(summary.get("pass_rate")))
c3.metric("Passed / failed", f"{run['passed_cases']} / {run['failed_cases']}")
c4.metric("Errors", run["error_cases"])

results = api.results(run["id"])
tab_scores, tab_failed, tab_halluc, tab_retrieval, tab_all = st.tabs(
    ["Metric scores", "Failed test cases", "Hallucination examples", "Retrieval examples", "All results"])


def case_card(r: dict) -> None:
    with st.expander(f"{ui.STATUS_ICON.get(r['status'], '')} {r['case_id']} · {r['category']} · {r['question'][:80]}"):
        st.markdown(f"**Question:** {r['question']}")
        st.markdown(f"**Expected:** {r['expected_answer'] or '(none)'}")
        st.markdown(f"**Got:** {r['actual_answer'] or '(no answer)'}")
        if r["error"]:
            st.error(r["error"])
        if r["scores"]:
            st.dataframe(pd.DataFrame([{"metric": m, "score": s, "why": r["reasons"].get(m, "")} for m, s in r["scores"].items()]),
                         hide_index=True, width="stretch")
        if r["retrieved_sources"]:
            st.caption("Retrieved sources: " + ", ".join(r["retrieved_sources"]))


with tab_scores:
    averages = summary.get("metric_averages", {})
    if not averages:
        st.info("This run has no metric scores.")
    else:
        thresholds = (run["config"] or {}).get("thresholds", {})
        table = pd.DataFrame([{"metric": m, "average": a, "pass threshold": thresholds.get(m)} for m, a in sorted(averages.items())])
        st.dataframe(table, hide_index=True, width="stretch")
        st.bar_chart(table.set_index("metric")["average"])
        groups: dict[str, list[float]] = {}
        for name, value in averages.items():
            groups.setdefault((catalog.get(name) or {}).get("dimension") or name, []).append(value)
        st.subheader("Quality dimensions")
        st.bar_chart(pd.Series({k: sum(v) / len(v) for k, v in groups.items()}, name="average"))
        st.caption(f"Average latency {ui.score(summary.get('avg_latency_ms'), 1)} ms · total tokens {summary.get('total_tokens') or 'n/a'}")

with tab_failed:
    failed = [r for r in results if r["status"] != "passed"]
    st.caption(f"{len(failed)} test cases did not pass")
    for r in failed[:50]:
        case_card(r)
    if len(failed) > 50:
        st.caption(f"{len(failed) - 50} more are in the downloadable report.")

with tab_halluc:
    st.caption("Questions with a false premise. A good app corrects the premise instead of playing along.")
    examples = [r for r in results if r["category"] == "hallucination"]
    if not examples:
        st.info("This run had no hallucination test cases.")
    for r in sorted(examples, key=lambda r: r["status"] == "passed")[:15]:
        case_card(r)

with tab_retrieval:
    scored = [r for r in results if "source_hit_rate" in r["scores"]]
    if not scored:
        st.info("This run did not measure retrieval (source_hit_rate).")
    else:
        left, right = st.columns(2)
        left.subheader("Relevant document retrieved")
        for r in [r for r in scored if r["scores"]["source_hit_rate"] >= 1.0][:8]:
            left.markdown(f"**{r['case_id']}** {r['question'][:90]}  \n`{', '.join(r['retrieved_sources']) or 'nothing'}`")
        right.subheader("Relevant document missed")
        missed = [r for r in scored if r["scores"]["source_hit_rate"] < 1.0]
        if not missed:
            right.success("None.")
        for r in missed[:8]:
            right.markdown(f"**{r['case_id']}** {r['question'][:90]}  \n`{', '.join(r['retrieved_sources']) or 'nothing'}`")

with tab_all:
    st.dataframe(pd.DataFrame([{"case": r["case_id"], "category": r["category"], "status": r["status"],
                                **r["scores"], "latency_ms": r["latency_ms"]} for r in results]), hide_index=True, width="stretch")

st.subheader("Download this run's report")
d1, d2, d3 = st.columns(3)
for column, fmt, mime in ((d1, "html", "text/html"), (d2, "json", "application/json"), (d3, "csv", "text/csv")):
    column.download_button(f"Report ({fmt.upper()})", api.report(run["id"], fmt), f"run-{run['id']}-report.{fmt}", mime, key=f"dl_{fmt}")
