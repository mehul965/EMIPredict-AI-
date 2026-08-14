# EDA - distribution plots, correlations, and a quick text summary,
# all dumped into ../reports/.
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
OUT = "../reports"

df = pd.read_csv("../data/EMI_dataset_clean.csv")

# eligibility split by scenario
fig, ax = plt.subplots(figsize=(9, 5))
pd.crosstab(df["emi_scenario"], df["emi_eligibility"], normalize="index").plot(
    kind="bar", stacked=True, ax=ax, colormap="viridis"
)
ax.set_ylabel("Proportion")
ax.set_title("EMI Eligibility Distribution by Scenario")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig(f"{OUT}/eligibility_by_scenario.png", dpi=130)
plt.close()

# credit score vs eligibility
fig, ax = plt.subplots(figsize=(7, 5))
sns.boxplot(data=df, x="emi_eligibility", y="credit_score", ax=ax,
            order=["Eligible", "High_Risk", "Not_Eligible"])
ax.set_title("Credit Score by Eligibility Class")
plt.tight_layout()
plt.savefig(f"{OUT}/credit_score_by_eligibility.png", dpi=130)
plt.close()

# correlation heatmap for the key numeric columns
key_cols = ["monthly_salary", "credit_score", "bank_balance", "emergency_fund",
            "current_emi_amount", "requested_amount", "max_monthly_emi"]
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(df[key_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
ax.set_title("Correlation: Key Financial Variables")
plt.tight_layout()
plt.savefig(f"{OUT}/correlation_heatmap.png", dpi=130)
plt.close()

# regression target distribution
fig, ax = plt.subplots(figsize=(7, 5))
sns.histplot(df["max_monthly_emi"], bins=60, kde=True, ax=ax, color="teal")
ax.set_title("Distribution of Max Monthly EMI (Regression Target)")
plt.tight_layout()
plt.savefig(f"{OUT}/max_emi_distribution.png", dpi=130)
plt.close()

# text summary
lines = []
lines.append("EMIPredict AI - EDA Summary\n" + "=" * 30 + "\n")
lines.append(f"Total records analysed: {len(df):,}\n")
lines.append("Eligibility class balance:\n" + df["emi_eligibility"].value_counts(normalize=True).round(3).to_string() + "\n")
lines.append("\nMean credit score by eligibility:\n" + df.groupby("emi_eligibility")["credit_score"].mean().round(1).to_string() + "\n")
lines.append("\nMean max_monthly_emi by scenario:\n" + df.groupby("emi_scenario")["max_monthly_emi"].mean().round(1).to_string() + "\n")
lines.append("\nCorrelation of credit_score with max_monthly_emi: "
              f"{df['credit_score'].corr(df['max_monthly_emi']):.3f}\n")

with open(f"{OUT}/eda_summary.txt", "w") as f:
    f.writelines(lines)

print("EDA complete. Plots + summary written to ../reports/")
print("".join(lines))
