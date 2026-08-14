import os
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Data Management | EMIPredict AI", page_icon="🗂️", layout="wide")
st.title("🗂️ Data Management")
st.caption("Lightweight CRUD interface over the applicant dataset (session-local; does not persist to disk).")

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data")
FULL_PATH = os.path.join(DATA_DIR, "EMI_dataset_clean.csv")
SAMPLE_PATH = os.path.join(DATA_DIR, "EMI_dataset_clean_sample.csv")

if "df_session" not in st.session_state:
    path = FULL_PATH if os.path.exists(FULL_PATH) else SAMPLE_PATH
    if os.path.exists(path):
        st.session_state.df_session = pd.read_csv(path).head(2000).reset_index(drop=True)
    else:
        st.session_state.df_session = pd.DataFrame()

df = st.session_state.df_session

if df.empty:
    st.error("No data available. Run the preprocessing pipeline first.")
    st.stop()

tab_view, tab_create, tab_update, tab_delete = st.tabs(["View / Search", "Create", "Update", "Delete"])

with tab_view:
    query = st.text_input("Search by emi_scenario or education (optional)")
    view = df
    if query:
        mask = df.apply(lambda r: query.lower() in str(r["emi_scenario"]).lower()
                         or query.lower() in str(r["education"]).lower(), axis=1)
        view = df[mask]
    st.dataframe(view, use_container_width=True, height=400)
    st.caption(f"Showing {len(view):,} of {len(df):,} loaded records (first 2,000 rows of the full dataset).")

with tab_create:
    st.write("Add a new applicant record to this session's working set.")
    with st.form("create_form"):
        c1, c2, c3 = st.columns(3)
        age = c1.number_input("Age", 18, 100, 30)
        salary = c2.number_input("Monthly Salary", 15000, 200000, 50000)
        credit_score = c3.number_input("Credit Score", 300, 850, 700)
        scenario = st.selectbox("EMI Scenario", df["emi_scenario"].unique())
        add = st.form_submit_button("Add Record")
    if add:
        new_row = df.iloc[0].to_dict()
        new_row.update({"age": age, "monthly_salary": salary, "credit_score": credit_score,
                         "emi_scenario": scenario})
        st.session_state.df_session = pd.concat(
            [df, pd.DataFrame([new_row])], ignore_index=True
        )
        st.success("Record added to session.")
        st.rerun()

with tab_update:
    st.write("Update a record's credit score by row index.")
    idx = st.number_input("Row index", 0, len(df) - 1, 0)
    new_score = st.number_input("New credit score", 300, 850, int(df.loc[idx, "credit_score"]))
    if st.button("Update"):
        st.session_state.df_session.loc[idx, "credit_score"] = new_score
        st.success(f"Row {idx} updated.")
        st.rerun()

with tab_delete:
    st.write("Remove a record by row index.")
    idx_del = st.number_input("Row index to delete", 0, len(df) - 1, 0, key="del_idx")
    if st.button("Delete", type="secondary"):
        st.session_state.df_session = df.drop(index=idx_del).reset_index(drop=True)
        st.success(f"Row {idx_del} deleted.")
        st.rerun()
