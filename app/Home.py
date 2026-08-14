import streamlit as st

st.set_page_config(
    page_title="EMIPredict AI",
    page_icon=":credit_card:",
    layout="wide",
)

st.title("EMIPredict AI")
st.subheader("Financial Risk Assessment")

st.markdown("""
Combines a classifier for EMI eligibility with a regressor for max safe
monthly EMI, both trained with MLflow tracking. Built for loan
officers/FinTech-style use cases where you want a quick eligibility
call plus an affordability number for a given applicant.

What's here:
- **Predict** - eligibility + max safe monthly EMI for a loan applicant
- **Explore Data** - EDA over the 400K-record training set
- **Model Performance** - compare all trained models and their metrics
- **Data Management** - CRUD-style browsing of the underlying dataset

Use the sidebar to move between pages.
""")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Training Records", "400,000")
col2.metric("Input Features", "22")
col3.metric("Best Classifier Accuracy", "98.6%")
col4.metric("Best Regressor RMSE", "~467 INR")

st.info(
    "Heads up - this deployment runs on a synthetic dataset generated to "
    "match the project's spec (5 EMI scenarios, 22 features), since the "
    "real EMI_dataset wasn't accessible. Swap in the real CSV via "
    "src/generate_data.py's loader to retrain on production data."
)
