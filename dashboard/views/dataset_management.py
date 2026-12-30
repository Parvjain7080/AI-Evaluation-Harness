import pandas as pd
import streamlit as st

from dashboard import api_client as api, ui

st.title("Dataset management")
ui.require_api()

# ---- upload (done first so the list below already includes the new dataset) ----
with st.expander("Upload a dataset (CSV or JSON)", expanded=False):
    with st.form("upload_form", clear_on_submit=True):
        name = st.text_input("Name")
        version = st.text_input("Version", value="1.0")
        description = st.text_input("Description (optional)")
        file = st.file_uploader("File", type=["csv", "json"])
        if st.form_submit_button("Upload"):
            if not name.strip() or file is None:
                st.warning("Give the dataset a name and choose a file.")
            else:
                try:
                    created = api.upload_dataset(name.strip(), version.strip() or "1.0", description, file.name, file.getvalue())
                    st.success(f"Uploaded '{created['name']}' v{created['version']} with {created['case_count']} test cases.")
                except api.ApiError as exc:
                    ui.show_error(exc)

datasets = api.datasets()
if not datasets:
    st.info("No datasets yet. Upload one above, or run `python -m scripts.load_golden` to load the sample set.")
    st.stop()

dataset = st.selectbox("Dataset", datasets, format_func=lambda d: f"{d['name']} v{d['version']} ({d['case_count']} cases)")
st.caption(dataset["description"] or "No description.")

# ---- browse ----
f1, f2, f3 = st.columns([2, 1, 1])
category = f1.selectbox("Category", ["all", *ui.CATEGORIES])
page_size = f2.number_input("Rows per page", min_value=5, max_value=200, value=25, step=5)
page = f3.number_input("Page", min_value=1, value=1, step=1)
listing = api.cases(dataset["id"], None if category == "all" else category, int(page_size), int((page - 1) * page_size))
st.caption(f"{listing['total']} matching test cases")
if listing["items"]:
    frame = pd.DataFrame([{"case_id": c["case_id"], "category": c["category"], "status": c["status"],
                           "question": c["question"], "expected_answer": c["expected_answer"]} for c in listing["items"]])
    st.dataframe(frame, hide_index=True, width="stretch")

e1, e2 = st.columns(2)
e1.download_button("Export JSON", api.export_dataset(dataset["id"], "json"), f"{dataset['name']}_v{dataset['version']}.json", "application/json")
e2.download_button("Export CSV", api.export_dataset(dataset["id"], "csv"), f"{dataset['name']}_v{dataset['version']}.csv", "text/csv")

# ---- add ----
st.subheader("Add a test case")
with st.form("add_case_form", clear_on_submit=True):
    a1, a2 = st.columns(2)
    new_id = a1.text_input("Case ID")
    new_category = a2.selectbox("Category", ui.CATEGORIES, key="add_category")
    new_question = st.text_area("Question")
    new_answer = st.text_area("Expected answer")
    new_context = st.text_area("Expected context (one passage per line)")
    new_sources = st.text_input("Expected source documents (comma separated)")
    if st.form_submit_button("Add test case"):
        try:
            api.create_case(dataset["id"], {
                "case_id": new_id.strip(), "question": new_question, "expected_answer": new_answer, "category": new_category,
                "expected_context": [line for line in new_context.splitlines() if line.strip()],
                "expected_sources": [s.strip() for s in new_sources.split(",") if s.strip()],
            })
            st.success(f"Added {new_id}.")
        except api.ApiError as exc:
            ui.show_error(exc)

# ---- edit / delete ----
st.subheader("Edit or delete a test case")
if listing["items"]:
    case = st.selectbox("Test case (from the page above)", listing["items"], format_func=lambda c: f"{c['case_id']}: {c['question'][:60]}")
    with st.form(f"edit_form_{dataset['id']}_{case['case_id']}"):
        question = st.text_area("Question", value=case["question"])
        answer = st.text_area("Expected answer", value=case["expected_answer"])
        current = ui.CATEGORIES.index(case["category"]) if case["category"] in ui.CATEGORIES else 0
        new_cat = st.selectbox("Category", ui.CATEGORIES, index=current, key="edit_category")
        context = st.text_area("Expected context (one passage per line)", value="\n".join(case["expected_context"]))
        sources = st.text_input("Expected source documents (comma separated)", value=", ".join(case["expected_sources"]))
        if st.form_submit_button("Save changes"):
            try:
                api.update_case(dataset["id"], case["case_id"], {
                    "question": question, "expected_answer": answer, "category": new_cat,
                    "expected_context": [line for line in context.splitlines() if line.strip()],
                    "expected_sources": [s.strip() for s in sources.split(",") if s.strip()],
                })
                st.success("Saved. Reload the page to see the change in the table.")
            except api.ApiError as exc:
                ui.show_error(exc)
    confirm_case = st.checkbox(f"Yes, delete {case['case_id']}", key="confirm_case_delete")
    if st.button("Delete test case", disabled=not confirm_case):
        try:
            api.delete_case(dataset["id"], case["case_id"])
            st.success(f"Deleted {case['case_id']}.")
        except api.ApiError as exc:
            ui.show_error(exc)

with st.expander("Danger zone"):
    confirm = st.checkbox(f"Yes, delete the whole dataset '{dataset['name']}' v{dataset['version']}", key="confirm_dataset_delete")
    if st.button("Delete dataset", disabled=not confirm):
        api.delete_dataset(dataset["id"])
        st.success("Dataset deleted. Past runs keep their results.")
