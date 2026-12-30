import pandas as pd
import streamlit as st

from dashboard import api_client as api, ui

st.title("Regression analysis")
ui.require_api()

runs = [r for r in api.runs() if r["status"] == "completed"]
if len(runs) < 2:
    st.info("You need at least two finished runs to compare. Run an evaluation twice, with different app versions.")
    st.stop()

wanted = st.session_state.get("selected_run_id")
candidate = st.selectbox("This run (candidate)", runs, index=next((i for i, r in enumerate(runs) if r["id"] == wanted), 0), format_func=ui.run_label)
others = [r for r in runs if r["id"] != candidate["id"]]
default_base = next((i for i, r in enumerate(others) if r["id"] == candidate.get("baseline_run_id")), 0)
baseline = st.selectbox("Compare with (baseline)", others, index=default_base, format_func=ui.run_label)

comparison = api.compare(baseline["id"], candidate["id"])
for warning in comparison["warnings"]:
    st.warning(warning)

st.subheader("Verdict for this run")
ui.show_verdict(candidate)
checks = ui.gate_checks_table(candidate)
if checks:
    st.dataframe(pd.DataFrame(checks), hide_index=True, width="stretch")

st.subheader("Score changes")
o, p = comparison["overall"], comparison["pass_rate"]
m1, m2, m3, m4 = st.columns(4)
m1.metric("Overall score", ui.score(o["candidate"]), None if o["change"] is None else f"{o['change']:+.3f}")
m2.metric("Pass rate", ui.score(p["candidate"]), None if p["change"] is None else f"{p['change']:+.3f}")
lat = comparison["latency_ms"]
m3.metric("Avg latency (ms)", ui.score(lat["candidate"], 1), None if lat["change"] is None else f"{lat['change']:+.1f}", delta_color="inverse")
tok = comparison["tokens"]
m4.metric("Total tokens", "n/a" if tok["candidate"] is None else int(tok["candidate"]), None if tok["change"] is None else int(tok["change"]), delta_color="inverse")

if comparison["dimensions"]:
    dims = pd.DataFrame(comparison["dimensions"]).rename(columns={"name": "dimension", "candidate": "this run"})
    dims["regressed"] = dims["change"].apply(lambda c: "❌ worse" if c is not None and c < -0.0001 else ("✅ better" if c is not None and c > 0.0001 else "same"))
    st.dataframe(dims[["dimension", "baseline", "this run", "change", "regressed"]], hide_index=True, width="stretch")
    if dims["change"].notna().any():
        st.bar_chart(dims.set_index("dimension")["change"])
else:
    st.info("There are no scores to compare. One of the runs has none, for example because every test case ended in an error. "
            "Open **Evaluation results** for that run to see why.")

st.subheader(f"Test cases that got worse ({comparison['regressed_count']})")
if comparison["regressed_cases"]:
    st.dataframe(pd.DataFrame(comparison["regressed_cases"]), hide_index=True, width="stretch")
else:
    st.success("None.")
if comparison["fixed_count"]:
    st.caption(f"{comparison['fixed_count']} test cases that failed in the baseline now pass.")

st.subheader("Actions")
a1, a2 = st.columns(2)
if a1.button("Make this run the baseline"):
    api.set_baseline(candidate["id"])
    st.success(f"Run #{candidate['id']} is now the baseline for {candidate['app_name']} on {candidate['dataset_name']} v{candidate['dataset_version']}.")
gate = a2.selectbox("Re-check this run against another gate", [g["name"] for g in api.gates()], key="recheck_gate")
if a2.button("Re-check"):
    try:
        updated = api.evaluate(candidate["id"], gate=gate, baseline_run_id=baseline["id"])
        st.success(f"New verdict: {updated['verdict']}")
    except api.ApiError as exc:
        ui.show_error(exc)
