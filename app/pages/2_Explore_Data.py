import os
import pandas as pd
import streamlit as st
import plotly.express as px

st.set_page_config(page_title="Explore Data | EMIPredict AI", page_icon=":bar_chart:", layout="wide")
st.title("Explore the Dataset")

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "data", "EMI_dataset_clean.csv")


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


try:
    df = load_data()
except FileNotFoundError:
    st.error("Cleaned dataset not found. Run `python src/preprocessing.py` first.")
    st.stop()

st.caption(f"{len(df):,} records · {df.shape[1]} columns")

scenarios = st.multiselect("Filter by EMI scenario", sorted(df["emi_scenario"].unique()),
                            default=sorted(df["emi_scenario"].unique()))
df_f = df[df["emi_scenario"].isin(scenarios)]

k1, k2, k3, k4 = st.columns(4)
k1.metric("Filtered Records", f"{len(df_f):,}")
k2.metric("Avg Monthly Salary", f"₹{df_f['monthly_salary'].mean():,.0f}")
k3.metric("Avg Credit Score", f"{df_f['credit_score'].mean():.0f}")
k4.metric("Eligible %", f"{(df_f['emi_eligibility'] == 'Eligible').mean() * 100:.1f}%")

tab1, tab2, tab3 = st.tabs(["Eligibility Breakdown", "Financial Distributions", "Correlations"])

with tab1:
    c1, c2 = st.columns(2)
    fig1 = px.histogram(df_f, x="emi_scenario", color="emi_eligibility", barnorm="percent",
                         title="Eligibility % by Scenario")
    c1.plotly_chart(fig1, use_container_width=True)

    fig2 = px.box(df_f, x="emi_eligibility", y="credit_score",
                   category_orders={"emi_eligibility": ["Eligible", "High_Risk", "Not_Eligible"]},
                   title="Credit Score by Eligibility")
    c2.plotly_chart(fig2, use_container_width=True)

with tab2:
    c1, c2 = st.columns(2)
    fig3 = px.histogram(df_f, x="max_monthly_emi", nbins=60, title="Max Monthly EMI Distribution")
    c1.plotly_chart(fig3, use_container_width=True)

    fig4 = px.histogram(df_f, x="monthly_salary", nbins=60, title="Monthly Salary Distribution")
    c2.plotly_chart(fig4, use_container_width=True)

with tab3:
    numeric_cols = ["monthly_salary", "credit_score", "bank_balance", "emergency_fund",
                     "current_emi_amount", "requested_amount", "max_monthly_emi"]
    corr = df_f[numeric_cols].corr()
    fig5 = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r",
                      title="Correlation Matrix - Key Financial Variables")
    st.plotly_chart(fig5, use_container_width=True)

st.subheader("Raw Data Sample")
st.dataframe(df_f.sample(min(500, len(df_f))), use_container_width=True, height=350)
