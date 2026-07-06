# Patient 30-Day Readmission Prediction

An end-to-end machine learning project that predicts whether a patient will be readmitted to hospital within 30 days of discharge, using demographic, clinical, and hospital-utilization features.

## Problem

Hospital readmissions are costly and, in many cases, preventable. Being able to flag high-risk patients before discharge lets care teams intervene early (follow-up calls, medication review, home care) instead of reacting after a readmission has already happened.

## Dataset

This project uses a **synthetically generated dataset** (`data/patient_readmission.csv`, 8,000 patients) built to mirror the structure and feature relationships of the well-known [UCI/Kaggle "Diabetes 130-US Hospitals"](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) readmission dataset — age, length of stay, number of medications/diagnoses, prior admissions/ER visits, lab activity, and admission type all influence readmission risk, with realistic noise added on top (`src/generate_data.py`).

The pipeline (EDA → feature engineering → modeling → evaluation) is written generically, so pointing `pd.read_csv()` at the real Kaggle dataset instead is a drop-in swap — the rest of the code does not need to change.

**Target:** `readmitted_30d` (binary) — 23.5% positive class (realistic imbalance for this problem).

## Approach

1. **EDA** (`src/eda.py`, also in the notebook) — class balance, correlation heatmap, readmission rate by prior admissions, age distribution by outcome.
2. **Feature engineering** — `ColumnTransformer` with `StandardScaler` for numeric features and `OneHotEncoder` for categorical features, wrapped in a single `sklearn.Pipeline`.
3. **Modeling** (`src/train_models.py`) — three classifiers trained and compared:
   - Logistic Regression (`class_weight="balanced"`)
   - Random Forest (`class_weight="balanced"`)
   - XGBoost (`scale_pos_weight` tuned for class imbalance)
4. **Evaluation** — Accuracy, Precision, Recall, F1, and ROC-AUC. Because this is an imbalanced healthcare problem, **recall on the positive class** is treated as the priority metric alongside AUC — missing a patient who will be readmitted is more costly than a false alarm.

## Results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression** | 0.649 | 0.357 | **0.612** | 0.451 | **0.702** |
| Random Forest | **0.708** | 0.391 | 0.439 | 0.414 | 0.684 |
| XGBoost | 0.665 | 0.361 | 0.553 | 0.437 | 0.682 |

**Logistic Regression was selected as the best model** — despite having the lowest raw accuracy, it has the highest recall and ROC-AUC, meaning it catches the most true readmissions, which matters more than overall accuracy on an imbalanced clinical dataset.

See `visuals/` for the correlation heatmap, ROC curve comparison, and feature importance plot.

## Key Findings

- Prior admissions and prior ER visits are the strongest predictors of 30-day readmission, consistent with clinical literature (past utilization predicts future utilization).
- Time in hospital and number of diagnoses also contribute meaningfully.
- Accuracy alone is misleading here: a model that just predicts "not readmitted" every time would already score ~76% accuracy while catching zero true positives — which is why precision/recall/AUC are reported alongside it.

## Project Structure

```
readmission-project/
├── data/
│   └── patient_readmission.csv
├── notebooks/
│   └── readmission_prediction.ipynb   # Full pipeline with outputs
├── src/
│   ├── generate_data.py               # Synthetic data generation
│   ├── eda.py                         # Exploratory data analysis
│   └── train_models.py                # Training + evaluation
├── models/
│   ├── results.json
│   └── model_comparison.csv
├── visuals/
│   ├── class_balance.png
│   ├── correlation_heatmap.png
│   ├── readmission_by_prior_admissions.png
│   ├── age_distribution.png
│   ├── roc_curves.png
│   └── feature_importance.png
├── requirements.txt
└── README.md
```

## How to Run

```bash
pip install -r requirements.txt
python src/generate_data.py
python src/eda.py
python src/train_models.py
```

Or open `notebooks/readmission_prediction.ipynb` for the full walkthrough with inline plots.

## Next Steps

- Hyperparameter tuning via `GridSearchCV` / `Optuna`
- Threshold tuning based on the real-world cost ratio of false negatives vs. false positives
- SHAP values for per-patient explainability
- Validation against the real Diabetes 130-US Hospitals dataset

## Tech Stack

Python · pandas · NumPy · scikit-learn · XGBoost · Matplotlib · Seaborn · Jupyter
