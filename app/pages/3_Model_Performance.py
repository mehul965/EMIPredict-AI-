import os
import sqlite3
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Model Performance | EMIPredict AI", page_icon="📈", layout="wide")
st.title("📈 Model Performance & MLflow Tracking")

MLRUNS_DB = os.path.join(os.path.dirname(__file__), "..", "..", "mlruns", "mlflow.db")


@st.cache_data
def load_runs():
    """Read MLflow's sqlite tracking store directly (no `mlflow` import),
    which avoids protobuf/Python-version compatibility issues on some
    cloud runtimes."""
    conn = sqlite3.connect(f"file:{MLRUNS_DB}?mode=ro", uri=True)
    try:
        experiments = pd.read_sql(
            "SELECT experiment_id, name FROM experiments WHERE name != 'Default'", conn
        )
        runs = pd.read_sql(
            "SELECT run_uuid, experiment_id, name AS run_name FROM runs", conn
        )
        metrics = pd.read_sql(
            "SELECT run_uuid, key, value FROM latest_metrics", conn
        )
        params = pd.read_sql(
            "SELECT run_uuid, key, value FROM params", conn
        )
    finally:
        conn.close()

    runs = runs.merge(experiments, on="experiment_id", how="inner")
    metrics_wide = metrics.pivot_table(index="run_uuid", columns="key", values="value", aggfunc="first")
    params_wide = params.pivot_table(index="run_uuid", columns="key", values="value", aggfunc="first")

    merged = runs.set_index("run_uuid").join(metrics_wide).join(params_wide, rsuffix="_param")
    return merged.reset_index()


if not os.path.exists(MLRUNS_DB):
    st.error("No MLflow tracking data found. Run `python src/train_models.py` first.")
    st.stop()

try:
    runs = load_runs()
except Exception as e:
    st.error(f"Couldn't read MLflow tracking data: {e}")
    st.stop()

if runs.empty:
    st.warning("No runs logged yet.")
    st.stop()

exp_choice = st.radio("Experiment", sorted(runs["name"].unique()), horizontal=True)
sub = runs[runs["name"] == exp_choice].copy()

metric_cols = [c for c in [
    "accuracy", "precision_macro", "recall_macro", "f1_macro", "roc_auc_macro",
    "rmse", "mae", "r2", "mape", "train_time_sec",
] if c in sub.columns]

for c in metric_cols:
    sub[c] = pd.to_numeric(sub[c], errors="coerce")

display_cols = ["run_name"] + metric_cols
st.subheader(f"{exp_choice} — run comparison")
st.dataframe(sub[display_cols].set_index("run_name").round(4), use_container_width=True)

if "Classification" in exp_choice:
    metric_options = [c for c in ["accuracy", "f1_macro", "precision_macro", "recall_macro"] if c in sub.columns]
else:
    metric_options = [c for c in ["rmse", "mae", "r2", "mape"] if c in sub.columns]

if metric_options:
    metric = st.selectbox("Metric to chart", metric_options)
    chart_df = sub[["run_name", metric]].set_index("run_name")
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
    "run locally: `mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db`."
)
