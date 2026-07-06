"""
Generates a synthetic patient dataset modeled on the structure of the
UCI/Kaggle 'Diabetes 130-US Hospitals' readmission dataset.

Note: This is SYNTHETIC data with realistic feature relationships baked in
(older age, more prior admissions, longer stays, more meds/diagnoses ->
higher readmission risk, with realistic noise). It is used here because
Kaggle is not reachable from this environment. If you want to reproduce
this on the real dataset, swap this script for a pandas.read_csv() of the
Kaggle "Diabetes 130-US hospitals" or "Hospital Readmissions" dataset --
the rest of the pipeline (features, models, evaluation) will work unchanged.
"""
import numpy as np
import pandas as pd

np.random.seed(42)
N = 8000

age = np.random.randint(18, 95, N)
gender = np.random.choice(["Male", "Female"], N)
time_in_hospital = np.random.randint(1, 15, N)
num_lab_procedures = np.random.randint(1, 100, N)
num_procedures = np.random.randint(0, 6, N)
num_medications = np.random.randint(1, 40, N)
num_diagnoses = np.random.randint(1, 16, N)
prior_admissions = np.random.poisson(1.2, N)
prior_er_visits = np.random.poisson(0.8, N)
a1c_tested = np.random.choice(["Not_Tested", "Normal", "High"], N, p=[0.5, 0.25, 0.25])
change_in_meds = np.random.choice(["No", "Yes"], N, p=[0.55, 0.45])
diabetes_med = np.random.choice(["No", "Yes"], N, p=[0.3, 0.7])
admission_type = np.random.choice(["Emergency", "Urgent", "Elective"], N, p=[0.55, 0.25, 0.2])
insurance = np.random.choice(["Medicare", "Medicaid", "Private", "Self-pay"], N, p=[0.4, 0.2, 0.35, 0.05])

# Build a latent risk score from realistic clinical relationships
risk = (
    0.020 * (age - 50)
    + 0.15 * time_in_hospital
    + 0.05 * num_medications
    + 0.20 * num_diagnoses
    + 0.9 * prior_admissions
    + 0.6 * prior_er_visits
    + 0.03 * num_lab_procedures
    + np.where(a1c_tested == "High", 1.2, 0)
    + np.where(change_in_meds == "Yes", 0.5, 0)
    + np.where(admission_type == "Emergency", 0.7, 0)
    + np.where(insurance == "Medicaid", 0.3, 0)
)

risk = (risk - risk.mean()) / risk.std()
noise = np.random.normal(0, 1.0, N)
logit = 0.9 * risk + noise - 1.6  # shift to keep positive class ~15-20%
prob = 1 / (1 + np.exp(-logit))
readmitted_30d = np.random.binomial(1, prob)

df = pd.DataFrame({
    "age": age,
    "gender": gender,
    "admission_type": admission_type,
    "insurance": insurance,
    "time_in_hospital": time_in_hospital,
    "num_lab_procedures": num_lab_procedures,
    "num_procedures": num_procedures,
    "num_medications": num_medications,
    "num_diagnoses": num_diagnoses,
    "prior_admissions": prior_admissions,
    "prior_er_visits": prior_er_visits,
    "a1c_tested": a1c_tested,
    "change_in_meds": change_in_meds,
    "diabetes_med": diabetes_med,
    "readmitted_30d": readmitted_30d,
})

df.to_csv("/home/claude/readmission-project/data/patient_readmission.csv", index=False)
print("Saved dataset:", df.shape)
print(df["readmitted_30d"].value_counts(normalize=True))
