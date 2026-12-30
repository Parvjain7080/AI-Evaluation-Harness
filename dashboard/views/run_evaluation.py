import json
import time

import streamlit as st

from dashboard import api_client as api, ui

st.title("Run evaluation")
ui.require_api()

datasets = api.datasets()
if not datasets:
    st.info("Add a dataset first (Dataset management).")
    st.stop()

# ---- what to test ----
dataset = st.selectbox("Dataset", datasets, format_func=lambda d: f"{d['name']} v{d['version']} ({d['case_count']} cases)")
kind = st.radio("AI application", ["Built-in mock RAG app", "Built-in mock RAG app (degraded)", "HTTP API", "Python (LangChain / LangGraph)"])

connector: dict = {"type": "mock", "degraded": kind.endswith("(degraded)")}
settings_ok = True
if kind == "HTTP API":
    url = st.text_input("Endpoint URL", placeholder="http://localhost:9000/chat")
    method = st.selectbox("Method", ["POST", "GET"])
    template_text = st.text_area("Request body (use {{question}})", value='{"question": "{{question}}"}')
    headers_text = st.text_area("Headers as JSON (secrets as ${ENV_NAME})", value="{}")
    answer_path = st.text_input("Answer path in the response", value="answer", help="e.g. choices.0.message.content")
    context_path = st.text_input("Retrieved context path (optional)")
    sources_path = st.text_input("Retrieved sources path (optional)")
    timeout = st.number_input("Timeout (seconds)", min_value=1.0, max_value=300.0, value=30.0)
    try:
        connector = {"type": "http", "url": url, "method": method, "request_template": json.loads(template_text),
                     "headers": json.loads(headers_text), "answer_path": answer_path, "timeout_s": timeout,
                     "context_path": context_path or None, "sources_path": sources_path or None}
    except json.JSONDecodeError:
        settings_ok = False
        st.error("The request body or the headers are not valid JSON.")
elif kind.startswith("Python"):
    target = st.text_input("Target (module.path:attribute)", placeholder="my_app.chain:rag_chain")
    st.caption("The server only allows this when it was started with EVAL_ALLOW_PYTHON_CONNECTORS=true.")
    connector = {"type": "python", "target": target}

n1, n2, n3 = st.columns(3)
app_name = n1.text_input("Application name", value="demo-rag")
app_version = n2.text_input("Application version", value="1.0")
model_name = n3.text_input("Model name", value="unknown")

# ---- how to score it ----
catalog = api.metrics()
lexical = [m["name"] for m in catalog if m["kind"] == "lexical"]
chosen = st.multiselect("Metrics", [m["name"] for m in catalog], default=lexical,
                        format_func=lambda n: next(f"{m['name']} ({m['kind']}{'' if m['available'] else ', not installed'})" for m in catalog if m["name"] == n))
by_name = {m["name"]: m for m in catalog}
with st.expander("Metric descriptions"):
    for name in chosen:
        st.markdown(f"**{name}**: {by_name[name]['description']}")

if any(by_name[n]["kind"] == "llm" for n in chosen):
    judge = api.judge_status()
    if judge["model_available"]:
        st.caption(f"LLM metrics will be judged by {judge['model']}. Each test case costs several model calls; try a small sample first.")
    else:
        st.warning(judge["message"])

thresholds: dict[str, float] = {}
with st.expander("Pass thresholds (a case passes a metric when its score reaches the threshold)"):
    for name in chosen:
        thresholds[name] = st.slider(name, 0.0, 1.0, float(by_name[name]["default_threshold"]), 0.05, key=f"th_{name}")

g1, g2, g3 = st.columns(3)
gate = g1.selectbox("Quality gate", [g["name"] for g in api.gates()])
baseline_mode = g2.selectbox("Compare with", ["Flagged baseline (if any)", "No baseline"])
sample = g3.number_input("Only the first N test cases (0 = all)", min_value=0, value=0, step=5)

# ---- go ----
if st.button("Start evaluation", type="primary", disabled=not (settings_ok and chosen)):
    payload = {
        "dataset_id": dataset["id"], "app_name": app_name, "app_version": app_version, "model_name": model_name,
        "connector": connector, "metrics": chosen, "thresholds": thresholds, "gate": gate,
        "use_baseline": baseline_mode.startswith("Flagged"),
    }
    if sample:
        payload["limit_cases"] = int(sample)
    try:
        started = api.start_run(payload)
    except api.ApiError as exc:
        ui.show_error(exc)
        st.stop()

    progress = st.progress(0.0, text="Starting…")
    while True:
        current = api.run(started["id"])
        done = current["processed_cases"]
        progress.progress(min(1.0, done / max(current["total_cases"], 1)), text=f"{done} of {current['total_cases']} test cases")
        if current["status"] in ("completed", "failed"):
            break
        time.sleep(0.5)

    st.session_state["selected_run_id"] = current["id"]
    if current["status"] == "failed":
        st.error(f"The run failed: {current['error_message']}")
    else:
        st.success(f"Run #{current['id']} finished in {ui.score(current['duration_s'], 1)} s. "
                   f"Overall score {ui.score(current['overall_score'])}.")
    ui.show_verdict(current)
    st.caption("Open **Evaluation results** or **Regression analysis** in the sidebar for the details.")
