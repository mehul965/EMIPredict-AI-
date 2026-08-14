# EMIPredict AI

Financial risk assessment tool for EMI (loan installment) approvals. Combines
a classifier for EMI eligibility with a regressor for max safe monthly EMI,
tracks experiments with MLflow, and ships a small Streamlit app on top.

Built this for the capstone. Quick note on the data: the brief pointed to a
Google Drive link for `EMI_dataset` that I couldn't get access to, so I wrote
a generator (`src/generate_data.py`) that produces synthetic data matching
the spec instead - 400,000 rows, 22 features, 5 EMI scenarios, both targets.
Everything downstream runs off that. If the real CSV becomes available, drop
it at `data/EMI_dataset.csv` with the same column names and the rest of the
pipeline doesn't need to change.

## Structure

```
emipredict/
├── data/                  raw, cleaned, feature-engineered CSVs (generated)
├── src/
│   ├── generate_data.py       synthetic data generator
│   ├── preprocessing.py       cleaning + quality checks + train/val/test split
│   ├── eda.py                 EDA plots + summary
│   ├── feature_engineering.py derived ratios, risk scores, preprocessor
│   └── train_models.py        6 models total + MLflow tracking + registry
├── models/                best_classifier.joblib, best_regressor.joblib (generated)
├── mlruns/                MLflow tracking store, sqlite (generated)
├── reports/                EDA plots, model_summary.txt (generated)
├── app/                   Streamlit app
│   ├── Home.py
│   └── pages/
│       ├── 1_Predict.py
│       ├── 2_Explore_Data.py
│       ├── 3_Model_Performance.py
│       └── 4_Data_Management.py
└── requirements.txt
```

## Running it

```bash
pip install -r requirements.txt

cd src
python generate_data.py --n_per_scenario 80000   # ~400K records, takes maybe 30s
python preprocessing.py                          # clean + split
python feature_engineering.py                    # derived features
python eda.py                                     # writes plots to ../reports/
python train_models.py                            # trains + logs all 6 models
```

`train_models.py` results on the validation split, for reference:

Classification (EMI eligibility)
| Model | Accuracy | F1 (macro) |
|---|---|---|
| Logistic Regression | 0.843 | 0.786 |
| Random Forest | 0.968 | 0.955 |
| XGBoost (best) | 0.986 | 0.981 |

Regression (max monthly EMI, INR)
| Model | RMSE | R2 |
|---|---|---|
| Linear Regression | 1666 | 0.982 |
| Random Forest | 498 | 0.998 |
| XGBoost (best) | 467 | 0.999 |

Both beat the brief's targets (accuracy > 90%, RMSE < 2000 INR). Every run
gets logged to MLflow with its params, metrics, and model artifact
(`mlruns/mlflow.db`, sqlite backend), and the best model of each type also
gets saved to `models/` so the app can load it directly without touching
MLflow at runtime.

To poke around the MLflow UI:
```bash
mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db
```

## Running the app

```bash
cd app
streamlit run Home.py
```

- **Predict** - fill in an applicant profile, get eligibility + max safe EMI
  from the registered models
- **Explore Data** - Plotly EDA over the full dataset
- **Model Performance** - compare all the MLflow-logged runs
- **Data Management** - basic CRUD demo over the applicant table (session
  only, doesn't write back to disk)

## Deploying

1. Push to GitHub - include `models/`, or add a build step that runs
   `train_models.py` on deploy.
2. On share.streamlit.io, point a new app at `app/Home.py`, requirements.txt
   at repo root.
3. Set Python to 3.11+ in the app's advanced settings.

## Swapping in the real dataset

Once the real `EMI_dataset.csv` shows up (same 22 feature columns plus
`emi_eligibility` and `max_monthly_emi`), put it at `data/EMI_dataset.csv`
and re-run `preprocessing.py` -> `feature_engineering.py` -> `train_models.py`.
Nothing else needs to change - `feature_engineering.py` is where the column
names are defined, so that's the one file that would need updating if the
real schema differs.
