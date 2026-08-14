# Synthetic EMI_dataset generator - stands in for the real dataset until
# I get access to the Google Drive link from the brief. Matches the spec:
# 22 features, 5 EMI scenarios, both targets.
#
# python generate_data.py --n_per_scenario 80000 --out ../data/EMI_dataset.csv
#
# default gives the full 400,000 rows (80k x 5 scenarios), use a smaller
# --n_per_scenario when just iterating locally
import argparse
import numpy as np
import pandas as pd

SCENARIOS = {
    "E-commerce Shopping EMI": {"amount": (10_000, 200_000), "tenure": (3, 24)},
    "Home Appliances EMI": {"amount": (20_000, 300_000), "tenure": (6, 36)},
    "Vehicle EMI": {"amount": (80_000, 1_500_000), "tenure": (12, 84)},
    "Personal Loan EMI": {"amount": (50_000, 1_000_000), "tenure": (12, 60)},
    "Education EMI": {"amount": (50_000, 500_000), "tenure": (6, 48)},
}

EDUCATION_LEVELS = ["High School", "Graduate", "Post Graduate", "Professional"]
EMPLOYMENT_TYPES = ["Private", "Government", "Self-employed"]
COMPANY_TYPES = ["Startup", "SME", "MNC", "Government Org"]
HOUSE_TYPES = ["Rented", "Own", "Family"]


def make_scenario_block(name, spec, n, rng):
    age = rng.integers(25, 61, n)
    gender = rng.choice(["Male", "Female"], n)
    marital_status = rng.choice(["Single", "Married"], n, p=[0.45, 0.55])
    education = rng.choice(EDUCATION_LEVELS, n, p=[0.15, 0.45, 0.30, 0.10])

    monthly_salary = np.clip(rng.normal(60_000, 35_000, n), 15_000, 200_000)
    employment_type = rng.choice(EMPLOYMENT_TYPES, n, p=[0.55, 0.20, 0.25])
    years_of_employment = np.clip(rng.exponential(5, n), 0, 35)
    company_type = rng.choice(COMPANY_TYPES, n)

    house_type = rng.choice(HOUSE_TYPES, n, p=[0.40, 0.35, 0.25])
    monthly_rent = np.where(
        house_type == "Rented", np.clip(rng.normal(15_000, 7_000, n), 2_000, 80_000), 0
    )
    family_size = rng.integers(1, 7, n)
    dependents = np.clip((family_size - rng.integers(1, 3, n)), 0, None)

    school_fees = np.where(dependents > 0, np.clip(rng.normal(3_000, 2_000, n), 0, 20_000), 0)
    college_fees = np.where(dependents > 1, np.clip(rng.normal(5_000, 4_000, n), 0, 40_000), 0)
    travel_expenses = np.clip(rng.normal(4_000, 2_000, n), 500, 25_000)
    groceries_utilities = np.clip(rng.normal(8_000, 3_500, n), 1_500, 40_000)
    other_monthly_expenses = np.clip(rng.normal(3_500, 2_500, n), 0, 30_000)

    existing_loans = rng.choice(["Yes", "No"], n, p=[0.35, 0.65])
    current_emi_amount = np.where(
        existing_loans == "Yes", np.clip(rng.normal(8_000, 6_000, n), 0, 60_000), 0
    )
    credit_score = np.clip(rng.normal(650, 90, n), 300, 850).astype(int)
    bank_balance = np.clip(rng.lognormal(9.5, 1.1, n), 1_000, 3_000_000)
    emergency_fund = np.clip(bank_balance * rng.uniform(0.05, 0.6, n), 0, 1_500_000)

    amt_lo, amt_hi = spec["amount"]
    ten_lo, ten_hi = spec["tenure"]
    requested_amount = rng.integers(amt_lo, amt_hi + 1, n)
    requested_tenure = rng.integers(ten_lo, ten_hi + 1, n)

    df = pd.DataFrame({
        "age": age,
        "gender": gender,
        "marital_status": marital_status,
        "education": education,
        "monthly_salary": monthly_salary.round(2),
        "employment_type": employment_type,
        "years_of_employment": years_of_employment.round(1),
        "company_type": company_type,
        "house_type": house_type,
        "monthly_rent": monthly_rent.round(2),
        "family_size": family_size,
        "dependents": dependents,
        "school_fees": school_fees.round(2),
        "college_fees": college_fees.round(2),
        "travel_expenses": travel_expenses.round(2),
        "groceries_utilities": groceries_utilities.round(2),
        "other_monthly_expenses": other_monthly_expenses.round(2),
        "existing_loans": existing_loans,
        "current_emi_amount": current_emi_amount.round(2),
        "credit_score": credit_score,
        "bank_balance": bank_balance.round(2),
        "emergency_fund": emergency_fund.round(2),
        "emi_scenario": name,
        "requested_amount": requested_amount,
        "requested_tenure": requested_tenure,
    })
    return df


def compute_targets(df, rng):
    total_expenses = (
        df["monthly_rent"] + df["school_fees"] + df["college_fees"]
        + df["travel_expenses"] + df["groceries_utilities"]
        + df["other_monthly_expenses"] + df["current_emi_amount"]
    )
    disposable_income = df["monthly_salary"] - total_expenses
    dti = (df["current_emi_amount"] + total_expenses) / df["monthly_salary"].clip(lower=1)

    # rough capacity model - disposable income scaled by credit, plus noise
    credit_factor = (df["credit_score"] - 300) / 550
    base_capacity = disposable_income.clip(lower=0) * (0.25 + 0.25 * credit_factor)
    noise = rng.normal(0, 400, len(df))
    max_monthly_emi = np.clip(base_capacity + noise, 500, 50_000)

    # implied EMI for the requested loan (standard amortization formula)
    annual_rate = 0.12
    monthly_rate = annual_rate / 12
    tenure = df["requested_tenure"].clip(lower=1)
    implied_emi = (
        df["requested_amount"] * monthly_rate * (1 + monthly_rate) ** tenure
    ) / (((1 + monthly_rate) ** tenure) - 1)

    ratio = implied_emi / max_monthly_emi.clip(lower=1)

    eligibility = np.select(
        [
            (ratio <= 0.85) & (df["credit_score"] >= 650) & (dti < 0.5),
            (ratio <= 1.15) & (df["credit_score"] >= 550) & (dti < 0.65),
        ],
        ["Eligible", "High_Risk"],
        default="Not_Eligible",
    )

    df["max_monthly_emi"] = max_monthly_emi.round(2)
    df["emi_eligibility"] = eligibility
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_per_scenario", type=int, default=80_000,
                     help="records per EMI scenario (default 80,000 -> 400,000 total)")
    ap.add_argument("--out", type=str, default="../data/EMI_dataset.csv")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    blocks = [make_scenario_block(name, spec, args.n_per_scenario, rng)
              for name, spec in SCENARIOS.items()]
    df = pd.concat(blocks, ignore_index=True)
    df = compute_targets(df, rng)

    # add a bit of messiness so it doesn't look too clean - some NaNs, some dupes
    for col in ["years_of_employment", "bank_balance", "credit_score"]:
        mask = rng.random(len(df)) < 0.01
        df.loc[mask, col] = np.nan
    dup_frac = 0.002
    dup_rows = df.sample(frac=dup_frac, random_state=args.seed)
    df = pd.concat([df, dup_rows], ignore_index=True)

    df = df.sample(frac=1, random_state=args.seed).reset_index(drop=True)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df):,} rows x {df.shape[1]} cols -> {args.out}")
    print(df["emi_eligibility"].value_counts(normalize=True))


if __name__ == "__main__":
    main()
