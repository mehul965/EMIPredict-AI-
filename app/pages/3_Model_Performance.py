import os
import pandas as pd
import streamlit as st
import mlflow

st.set_page_config(page_title="Model Performance | EMIPredict AI", page_icon=":chart_with_upwards_trend:", layout="wide")
st.title("Model Performance & MLflow Tracking")

MLRUNS_DB = os.path.join(os.path.dirname(__file__), "..", "..", "mlruns", "mlflow.db")


@st.cache_data
def load_runs():
    mlflow.set_tracking_uri(f"sqlite:///{MLRUNS_DB}")
    client = mlflow.tracking.MlflowClient()
    frames = []
    for exp in client.search_experiments():
        if exp.name == "Default":
            continue
        runs = mlflow.search_runs(experiment_ids=[exp.experiment_id])
        if not runs.empty:
            runs["experiment"] = exp.name
            frames.append(runs)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


if not os.path.exists(MLRUNS_DB):
    st.error("No MLflow tracking data found. Run `python src/train_models.py` first.")
    st.stop()

runs = load_runs()
if runs.empty:
    st.warning("No runs logged yet.")
    st.stop()

exp_choice = st.radio("Experiment", runs["experiment"].unique(), horizontal=True)
sub = runs[runs["experiment"] == exp_choice].copy()
sub["model"] = sub["tags.mlflow.runName"]

metric_cols = [c for c in sub.columns if c.startswith("metrics.")]
display_cols = ["model"] + metric_cols
sub_display = sub[display_cols].rename(columns=lambda c: c.replace("metrics.", ""))

st.subheader(f"{exp_choice} - run comparison")
st.dataframe(sub_display.set_index("model"), use_container_width=True)

if "Classification" in exp_choice:
    metric = st.selectbox("Metric to chart", ["accuracy", "f1_macro", "precision_macro", "recall_macro"])
else:
    metric = st.selectbox("Metric to chart", ["rmse", "mae", "r2", "mape"])

if f"metrics.{metric}" in sub.columns:
    chart_df = sub[["tags.mlflow.runName", f"metrics.{metric}"]].rename(
        columns={"tags.mlflow.runName": "model", f"metrics.{metric}": metric}
    ).set_index("model")
    st.bar_chart(chart_df)

st.divider()
summary_path = os.path.join(os.path.dirname(__file__), "..", "..", "reports", "model_summary.txt")
if os.path.exists(summary_path):
    st.subheader("Best Model Summary")
    with open(summary_path) as f:
        st.code(f.read(), language=None)

st.caption(
    "This view reads directly from the MLflow tracking store "
    "(`mlruns/mlflow.db`). For the full MLflow UI with artifact browsing, "
    "run `mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db`."
)
