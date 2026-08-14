# Loads the raw EMI_dataset, does a quality check, cleans it up, and
# splits into train/val/test for everything downstream.
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

RAW_PATH = "../data/EMI_dataset.csv"
CLEAN_PATH = "../data/EMI_dataset_clean.csv"

NUMERIC_COLS = [
    "age", "monthly_salary", "years_of_employment", "monthly_rent",
    "family_size", "dependents", "school_fees", "college_fees",
    "travel_expenses", "groceries_utilities", "other_monthly_expenses",
    "current_emi_amount", "credit_score", "bank_balance", "emergency_fund",
    "requested_amount", "requested_tenure",
]


def quality_report(df: pd.DataFrame) -> pd.DataFrame:
    report = pd.DataFrame({
        "dtype": df.dtypes,
        "missing": df.isna().sum(),
        "missing_pct": (df.isna().mean() * 100).round(2),
        "n_unique": df.nunique(),
    })
    return report.sort_values("missing", ascending=False)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df = df.drop_duplicates()
    dupes_removed = before - len(df)

    # median for numeric, mode for everything else
    for col in NUMERIC_COLS:
        if col in df.columns and df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())
    for col in df.select_dtypes(include="object").columns:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].mode().iloc[0])

    # a few sanity clips
    df["credit_score"] = df["credit_score"].clip(300, 850)
    df["age"] = df["age"].clip(18, 100)
    df = df[df["monthly_salary"] > 0].reset_index(drop=True)

    print(f"Removed {dupes_removed} duplicate rows. Final shape: {df.shape}")
    return df


def split(df: pd.DataFrame, target_cls="emi_eligibility", seed=42):
    train_val, test = train_test_split(
        df, test_size=0.15, random_state=seed, stratify=df[target_cls]
    )
    train, val = train_test_split(
        train_val, test_size=0.1765, random_state=seed, stratify=train_val[target_cls]
    )  # roughly 70/15/15
    print(f"train={len(train)} val={len(val)} test={len(test)}")
    return train, val, test


if __name__ == "__main__":
    df = pd.read_csv(RAW_PATH)
    print("Quality report (before cleaning):")
    print(quality_report(df).head(10))

    df_clean = clean(df)
    df_clean.to_csv(CLEAN_PATH, index=False)

    train, val, test = split(df_clean)
    train.to_csv("../data/train.csv", index=False)
    val.to_csv("../data/val.csv", index=False)
    test.to_csv("../data/test.csv", index=False)
    print("Saved cleaned data and train/val/test splits to ../data/")
