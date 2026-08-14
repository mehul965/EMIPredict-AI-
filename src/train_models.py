# Trains 3 classification models (EMI eligibility) and 3 regression models
# (max monthly EMI), logs everything to MLflow, and saves the best of each
# to models/.
#
# cd src && python3 train_models.py
import time
import joblib
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    mean_squared_error, mean_absolute_error, r2_score,
)
from xgboost import XGBClassifier, XGBRegressor
from sklearn.preprocessing import LabelEncoder

from feature_engineering import build_features, build_preprocessor

MLFLOW_URI = "sqlite:///../mlruns/mlflow.db"
mlflow.set_tracking_uri(MLFLOW_URI)

CLASS_TARGET = "emi_eligibility"
REG_TARGET = "max_monthly_emi"


def load(split):
    df = pd.read_csv(f"../data/{split}_fe.csv")
    return df


def mape(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    mask = y_true != 0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def train_classification(train, val, sample_n=60_000, seed=42):
    mlflow.set_experiment("EMIPredict_Classification")
    Xtr = train.sample(n=min(sample_n, len(train)), random_state=seed)
    le = LabelEncoder().fit(train[CLASS_TARGET])
    ytr = pd.Series(le.transform(Xtr[CLASS_TARGET]), index=Xtr.index)
    Xval = val
    yval_enc = pd.Series(le.transform(val[CLASS_TARGET]), index=val.index)
    yval = val[CLASS_TARGET]  # original labels, used for label-based metrics display

    drop_cols = [CLASS_TARGET, REG_TARGET]
    models = {
        "LogisticRegression": LogisticRegression(max_iter=500),
        "RandomForestClassifier": RandomForestClassifier(
            n_estimators=200, max_depth=14, n_jobs=-1, random_state=seed
        ),
        "XGBoostClassifier": XGBClassifier(
            n_estimators=250, max_depth=6, learning_rate=0.1,
            eval_metric="mlogloss", n_jobs=-1, random_state=seed
        ),
    }

    results = {}
    for name, clf in models.items():
        with mlflow.start_run(run_name=name):
            pre = build_preprocessor()
            pipe = Pipeline([("pre", pre), ("clf", clf)])
            t0 = time.time()
            pipe.fit(Xtr.drop(columns=drop_cols), ytr)
            train_time = time.time() - t0

            preds = pipe.predict(Xval.drop(columns=drop_cols))
            proba = None
            try:
                proba = pipe.predict_proba(Xval.drop(columns=drop_cols))
            except Exception:
                pass

            acc = accuracy_score(yval_enc, preds)
            prec = precision_score(yval_enc, preds, average="macro", zero_division=0)
            rec = recall_score(yval_enc, preds, average="macro", zero_division=0)
            f1 = f1_score(yval_enc, preds, average="macro", zero_division=0)
            auc = np.nan
            if proba is not None:
                try:
                    auc = roc_auc_score(pd.get_dummies(yval_enc), proba, average="macro", multi_class="ovr")
                except Exception:
                    pass

            mlflow.log_params({"model": name, "train_rows": len(Xtr)})
            mlflow.log_metrics({
                "accuracy": acc, "precision_macro": prec, "recall_macro": rec,
                "f1_macro": f1, "train_time_sec": train_time,
                **({"roc_auc_macro": auc} if not np.isnan(auc) else {}),
            })
            mlflow.sklearn.log_model(pipe, "model", serialization_format="cloudpickle")

            results[name] = {"pipe": pipe, "accuracy": acc, "f1_macro": f1}
            print(f"[CLS] {name}: acc={acc:.4f} f1_macro={f1:.4f} ({train_time:.1f}s)")

    best_name = max(results, key=lambda k: results[k]["f1_macro"])
    print(f"Best classification model: {best_name}")
    joblib.dump(results[best_name]["pipe"], "../models/best_classifier.joblib")
    joblib.dump(le, "../models/label_encoder.joblib")
    return best_name, results


def train_regression(train, val, sample_n=60_000, seed=42):
    mlflow.set_experiment("EMIPredict_Regression")
    Xtr = train.sample(n=min(sample_n, len(train)), random_state=seed)
    ytr = Xtr[REG_TARGET]
    Xval, yval = val, val[REG_TARGET]

    drop_cols = [CLASS_TARGET, REG_TARGET]
    models = {
        "LinearRegression": LinearRegression(),
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=200, max_depth=14, n_jobs=-1, random_state=seed
        ),
        "XGBoostRegressor": XGBRegressor(
            n_estimators=300, max_depth=6, learning_rate=0.08, n_jobs=-1, random_state=seed
        ),
    }

    results = {}
    for name, reg in models.items():
        with mlflow.start_run(run_name=name):
            pre = build_preprocessor()
            pipe = Pipeline([("pre", pre), ("reg", reg)])
            t0 = time.time()
            pipe.fit(Xtr.drop(columns=drop_cols), ytr)
            train_time = time.time() - t0

            preds = pipe.predict(Xval.drop(columns=drop_cols))
            rmse = float(np.sqrt(mean_squared_error(yval, preds)))
            mae = mean_absolute_error(yval, preds)
            r2 = r2_score(yval, preds)
            mape_val = mape(yval, preds)

            mlflow.log_params({"model": name, "train_rows": len(Xtr)})
            mlflow.log_metrics({
                "rmse": rmse, "mae": mae, "r2": r2, "mape": mape_val,
                "train_time_sec": train_time,
            })
            mlflow.sklearn.log_model(pipe, "model", serialization_format="cloudpickle")

            results[name] = {"pipe": pipe, "rmse": rmse, "r2": r2}
            print(f"[REG] {name}: rmse={rmse:.1f} r2={r2:.4f} ({train_time:.1f}s)")

    best_name = min(results, key=lambda k: results[k]["rmse"])
    print(f"Best regression model: {best_name}")
    joblib.dump(results[best_name]["pipe"], "../models/best_regressor.joblib")
    return best_name, results


if __name__ == "__main__":
    train = load("train")
    val = load("val")

    print("Training classification models...")
    best_cls, cls_results = train_classification(train, val)

    print("\nTraining regression models...")
    best_reg, reg_results = train_regression(train, val)

    with open("../reports/model_summary.txt", "w") as f:
        f.write("Classification results (validation set):\n")
        for name, r in cls_results.items():
            f.write(f"  {name}: accuracy={r['accuracy']:.4f} f1_macro={r['f1_macro']:.4f}\n")
        f.write(f"  BEST: {best_cls}\n\n")
        f.write("Regression results (validation set):\n")
        for name, r in reg_results.items():
            f.write(f"  {name}: rmse={r['rmse']:.1f} r2={r['r2']:.4f}\n")
        f.write(f"  BEST: {best_reg}\n")

    print("\nDone. Best models saved to ../models/. MLflow logs in ../mlruns/")
