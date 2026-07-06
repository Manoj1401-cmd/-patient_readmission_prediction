"""
Exploratory Data Analysis for the patient readmission dataset.
Generates summary stats + saves visualizations to visuals/.
"""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("/home/claude/readmission-project/data/patient_readmission.csv")

print("Shape:", df.shape)
print("\nMissing values:\n", df.isnull().sum())
print("\nClass balance:\n", df["readmitted_30d"].value_counts(normalize=True))
print("\nNumeric summary:\n", df.describe())

# 1. Class balance plot
plt.figure(figsize=(5, 4))
sns.countplot(x="readmitted_30d", data=df, palette=["#4C72B0", "#C44E52"])
plt.title("30-Day Readmission Class Balance")
plt.xlabel("Readmitted within 30 days")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("/home/claude/readmission-project/visuals/class_balance.png", dpi=120)
plt.close()

# 2. Correlation heatmap of numeric features
plt.figure(figsize=(9, 7))
numeric_cols = df.select_dtypes(include="number").columns
sns.heatmap(df[numeric_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Correlation Heatmap - Numeric Features")
plt.tight_layout()
plt.savefig("/home/claude/readmission-project/visuals/correlation_heatmap.png", dpi=120)
plt.close()

# 3. Readmission rate by prior admissions
plt.figure(figsize=(6, 4))
rate_by_prior = df.groupby("prior_admissions")["readmitted_30d"].mean()
rate_by_prior.plot(kind="bar", color="#55A868")
plt.title("Readmission Rate by Prior Admissions")
plt.xlabel("Prior Admissions")
plt.ylabel("Readmission Rate")
plt.tight_layout()
plt.savefig("/home/claude/readmission-project/visuals/readmission_by_prior_admissions.png", dpi=120)
plt.close()

# 4. Age distribution split by outcome
plt.figure(figsize=(6, 4))
sns.kdeplot(data=df, x="age", hue="readmitted_30d", fill=True, common_norm=False, alpha=0.4)
plt.title("Age Distribution by Readmission Outcome")
plt.tight_layout()
plt.savefig("/home/claude/readmission-project/visuals/age_distribution.png", dpi=120)
plt.close()

print("\nEDA plots saved to visuals/")
