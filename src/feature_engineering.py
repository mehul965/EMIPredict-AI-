# Derives the financial ratio / risk-score features and builds the
# preprocessing pipeline (encoding + scaling) that all the models share.
# Other scripts just import build_features / build_preprocessor from here.
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder

CATEGORICAL_COLS = [
    "gender", "marital_status", "education", "employment_type",
    "company_type", "house_type", "existing_loans", "emi_scenario",
]

BASE_NUMERIC_COLS = [
    "age", "monthly_salary", "years_of_employment", "monthly_rent",
    "family_size", "dependents", "school_fees", "college_fees",
    "travel_expenses", "groceries_utilities", "other_monthly_expenses",
    "current_emi_amount", "credit_score", "bank_balance", "emergency_fund",
    "requested_amount", "requested_tenure",
]

ENGINEERED_NUMERIC_COLS = [
    "total_monthly_expenses", "debt_to_income_ratio", "expense_to_income_ratio",
    "affordability_ratio", "credit_risk_score", "employment_stability_score",
    "savings_ratio", "dependents_per_income", "implied_emi",
]

ALL_NUMERIC_COLS = BASE_NUMERIC_COLS + ENGINEERED_NUMERIC_COLS


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    income = df["monthly_salary"].clip(lower=1)

    df["total_monthly_expenses"] = (
        df["monthly_rent"] + df["school_fees"] + df["college_fees"]
        + df["travel_expenses"] + df["groceries_utilities"]
        + df["other_monthly_expenses"] + df["current_emi_amount"]
    )
    df["debt_to_income_ratio"] = (df["current_emi_amount"] / income).round(4)
    df["expense_to_income_ratio"] = (df["total_monthly_expenses"] / income).round(4)
    df["affordability_ratio"] = ((income - df["total_monthly_expenses"]) / income).round(4)

    # credit score normalized 0-1, minus a penalty if they already have a loan
    df["credit_risk_score"] = (
        (df["credit_score"] - 300) / 550 - 0.3 * (df["existing_loans"] == "Yes").astype(int)
    ).round(4)

    # govt/MNC jobs count as more stable, plus a tenure component
    stability_bonus = df["company_type"].map(
        {"Government Org": 0.2, "MNC": 0.15, "SME": 0.05, "Startup": 0.0}
    ).fillna(0)
    df["employment_stability_score"] = (
        np.clip(df["years_of_employment"] / 20, 0, 1) + stability_bonus
    ).round(4)

    df["savings_ratio"] = (df["emergency_fund"] / (df["bank_balance"] + 1)).round(4)
    df["dependents_per_income"] = (df["dependents"] / (income / 10_000)).round(4)

    annual_rate = 0.12
    monthly_rate = annual_rate / 12
    tenure = df["requested_tenure"].clip(lower=1)
    df["implied_emi"] = (
        df["requested_amount"] * monthly_rate * (1 + monthly_rate) ** tenure
    ) / (((1 + monthly_rate) ** tenure) - 1)
    df["implied_emi"] = df["implied_emi"].round(2)

    return df


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), ALL_NUMERIC_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_COLS),
        ]
    )


if __name__ == "__main__":
    for split in ["train", "val", "test"]:
        df = pd.read_csv(f"../data/{split}.csv")
        df_fe = build_features(df)
        df_fe.to_csv(f"../data/{split}_fe.csv", index=False)
        print(f"{split}: {df_fe.shape}")
