import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import joblib
import pandas as pd
import streamlit as st
from feature_engineering import build_features

st.set_page_config(page_title="Predict | EMIPredict AI", page_icon=":crystal_ball:", layout="wide")
st.title("EMI Prediction")

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "models")


@st.cache_resource
def load_models():
    clf = joblib.load(os.path.join(MODEL_DIR, "best_classifier.joblib"))
    reg = joblib.load(os.path.join(MODEL_DIR, "best_regressor.joblib"))
    le = joblib.load(os.path.join(MODEL_DIR, "label_encoder.joblib"))
    return clf, reg, le


try:
    clf, reg, le = load_models()
except FileNotFoundError:
    st.error("Trained models not found. Run `python src/train_models.py` first.")
    st.stop()

st.markdown("Fill in an applicant's profile below to get an eligibility call and a safe EMI estimate.")

with st.form("prediction_form"):
    st.subheader("Personal & Employment")
    c1, c2, c3, c4 = st.columns(4)
    age = c1.number_input("Age", 18, 100, 32)
    gender = c2.selectbox("Gender", ["Male", "Female"])
    marital_status = c3.selectbox("Marital Status", ["Single", "Married"])
    education = c4.selectbox("Education", ["High School", "Graduate", "Post Graduate", "Professional"])

    c1, c2, c3, c4 = st.columns(4)
    monthly_salary = c1.number_input("Monthly Salary (INR)", 15000, 200000, 60000, step=1000)
    employment_type = c2.selectbox("Employment Type", ["Private", "Government", "Self-employed"])
    years_of_employment = c3.number_input("Years of Employment", 0.0, 40.0, 5.0)
    company_type = c4.selectbox("Company Type", ["Startup", "SME", "MNC", "Government Org"])

    st.subheader("Housing & Family")
    c1, c2, c3, c4 = st.columns(4)
    house_type = c1.selectbox("House Type", ["Rented", "Own", "Family"])
    monthly_rent = c2.number_input("Monthly Rent (INR)", 0, 100000, 10000, step=500)
    family_size = c3.number_input("Family Size", 1, 15, 3)
    dependents = c4.number_input("Dependents", 0, 10, 1)

    st.subheader("Monthly Obligations")
    c1, c2, c3, c4, c5 = st.columns(5)
    school_fees = c1.number_input("School Fees", 0, 50000, 0)
    college_fees = c2.number_input("College Fees", 0, 50000, 0)
    travel_expenses = c3.number_input("Travel Expenses", 0, 50000, 4000)
    groceries_utilities = c4.number_input("Groceries & Utilities", 0, 80000, 8000)
    other_monthly_expenses = c5.number_input("Other Expenses", 0, 50000, 3000)

    st.subheader("Financial Status & Credit History")
    c1, c2, c3, c4, c5 = st.columns(5)
    existing_loans = c1.selectbox("Existing Loans?", ["No", "Yes"])
    current_emi_amount = c2.number_input("Current EMI (INR)", 0, 100000, 0)
    credit_score = c3.number_input("Credit Score", 300, 850, 700)
    bank_balance = c4.number_input("Bank Balance (INR)", 0, 5000000, 100000, step=5000)
    emergency_fund = c5.number_input("Emergency Fund (INR)", 0, 2000000, 30000, step=5000)

    st.subheader("Loan Application")
    c1, c2, c3 = st.columns(3)
    emi_scenario = c1.selectbox("EMI Scenario", [
        "E-commerce Shopping EMI", "Home Appliances EMI", "Vehicle EMI",
        "Personal Loan EMI", "Education EMI",
    ])
    requested_amount = c2.number_input("Requested Amount (INR)", 5000, 2000000, 100000, step=5000)
    requested_tenure = c3.number_input("Requested Tenure (months)", 3, 96, 24)

    submitted = st.form_submit_button("Predict", type="primary", use_container_width=True)

if submitted:
    row = pd.DataFrame([{
        "age": age, "gender": gender, "marital_status": marital_status, "education": education,
        "monthly_salary": monthly_salary, "employment_type": employment_type,
        "years_of_employment": years_of_employment, "company_type": company_type,
        "house_type": house_type, "monthly_rent": monthly_rent, "family_size": family_size,
        "dependents": dependents, "school_fees": school_fees, "college_fees": college_fees,
        "travel_expenses": travel_expenses, "groceries_utilities": groceries_utilities,
        "other_monthly_expenses": other_monthly_expenses, "existing_loans": existing_loans,
        "current_emi_amount": current_emi_amount, "credit_score": credit_score,
        "bank_balance": bank_balance, "emergency_fund": emergency_fund,
        "emi_scenario": emi_scenario, "requested_amount": requested_amount,
        "requested_tenure": requested_tenure,
    }])
    row_fe = build_features(row)

    pred_class_enc = clf.predict(row_fe)[0]
    pred_class = le.inverse_transform([pred_class_enc])[0]
    pred_max_emi = reg.predict(row_fe)[0]

    st.divider()
    st.subheader("Result")
    r1, r2 = st.columns(2)

    color = {"Eligible": "green", "High_Risk": "orange", "Not_Eligible": "red"}[pred_class]
    with r1:
        st.markdown(f"### Eligibility: :{color}[{pred_class.replace('_', ' ')}]")
        if hasattr(clf, "predict_proba"):
            proba = clf.predict_proba(row_fe)[0]
            proba_df = pd.DataFrame({
                "class": le.inverse_transform(range(len(proba))),
                "probability": proba,
            }).sort_values("probability", ascending=False)
            st.bar_chart(proba_df.set_index("class"))

    with r2:
        st.metric("Max Safe Monthly EMI", f"₹{pred_max_emi:,.0f}")
        implied = row_fe["implied_emi"].iloc[0]
        st.metric("Implied EMI for Requested Loan", f"₹{implied:,.0f}",
                   delta=f"{implied - pred_max_emi:,.0f} vs. max safe EMI",
                   delta_color="inverse")
