"""Streamlit dashboard.   streamlit run dashboard/app.py   (the API must be running)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))     # so "import dashboard" works from any folder

import streamlit as st  # noqa: E402

st.set_page_config(page_title="AI Evaluation Harness", page_icon="🧪", layout="wide")

pages = [
    st.Page("views/overview.py", title="Overview", icon="📊", default=True),
    st.Page("views/dataset_management.py", title="Dataset management", icon="🗂️"),
    st.Page("views/run_evaluation.py", title="Run evaluation", icon="▶️"),
    st.Page("views/evaluation_results.py", title="Evaluation results", icon="🧾"),
    st.Page("views/regression_analysis.py", title="Regression analysis", icon="📉"),
    st.Page("views/evaluation_history.py", title="Evaluation history", icon="🕘"),
]
st.navigation(pages).run()
