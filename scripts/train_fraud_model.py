"""
Train the XGBoost fraud model on the Kaggle "Vehicle Claim Fraud Detection" dataset.

Run from the project folder (PowerShell):
    backend\\.venv\\Scripts\\python.exe scripts\\train_fraud_model.py

Reads:   data/fraud/fraud_oracle.csv
Writes:  models/fraud_model.joblib   (model + encoder + threshold, used by the app)
         models/fraud_metrics.json   (numbers for your report)

What it does:
 1. Loads the data and keeps only the features our app can collect (no Sex / MaritalStatus).
 2. Checks that every value our app can produce exists in the real data.
 3. Splits 60% train / 20% validation / 20% test, keeping the 6% fraud rate in each.
 4. Trains XGBoost (with extra weight on the rare fraud class) and a Logistic Regression baseline.
 5. Picks the decision threshold on the validation set (best F1 with recall >= 0.80).
 6. Reports precision, recall, F1, ROC-AUC, PR-AUC and the confusion matrix on the unseen test set.
 7. Shows which features drive fraud scores most (SHAP values from XGBoost).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.fraud.features import APP_VALUES, CALENDAR_FEATURES, EXCLUDED, FEATURES  # noqa: E402
from app.fraud.model import feature_slices  # noqa: E402

TARGET = "FraudFound_P"
SEED = 42
MIN_RECALL = 0.80


def choose_threshold(y_true, proba) -> float:
    """Best F1 among thresholds that still catch at least MIN_RECALL of fraud."""
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    precision, recall = precision[:-1], recall[:-1]
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-9, None)
    ok = recall >= MIN_RECALL
    best = np.argmax(np.where(ok, f1, -1)) if ok.any() else np.argmax(f1)
    return float(thresholds[best])


def evaluate(name, y_true, proba, threshold) -> dict:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    m = {
        "model": name,
        "threshold": round(threshold, 4),
        "precision": round(precision_score(y_true, pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, pred), 4),
        "f1": round(f1_score(y_true, pred), 4),
        "roc_auc": round(roc_auc_score(y_true, proba), 4),
        "pr_auc": round(average_precision_score(y_true, proba), 4),
        "confusion_matrix": {"true_negative": int(tn), "false_positive": int(fp),
                             "false_negative": int(fn), "true_positive": int(tp)},
    }
    print(f"\n--- {name} (threshold {m['threshold']}) on the unseen test set ---")
    print(f"Precision {m['precision']:.3f} | Recall {m['recall']:.3f} | F1 {m['f1']:.3f} | "
          f"ROC-AUC {m['roc_auc']:.3f} | PR-AUC {m['pr_auc']:.3f}")
    print(f"Fraud caught: {tp} of {tp + fn}   |   Genuine claims flagged for review: {fp} of {fp + tn}")
    return m


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(PROJECT_ROOT / "data" / "fraud" / "fraud_oracle.csv"))
    parser.add_argument("--out", default=str(PROJECT_ROOT / "models"))
    parser.add_argument("--no-calendar", action="store_true",
                        help="leave out Month, DayOfWeek, MonthClaimed, DayOfWeekClaimed")
    args = parser.parse_args()

    features = [f for f in FEATURES if not (args.no_calendar and f in CALENDAR_FEATURES)]
    suffix = "_no_calendar" if args.no_calendar else ""
    if args.no_calendar:
        print("Training WITHOUT calendar columns:", ", ".join(CALENDAR_FEATURES))

    # 1. Load --------------------------------------------------------------
    df = pd.read_csv(args.data)
    print(f"Loaded {len(df):,} claims, {int(df[TARGET].sum()):,} fraud ({df[TARGET].mean():.1%}).")
    print("\nColumns left out on purpose:")
    for col, why in EXCLUDED.items():
        if col in df.columns:
            print(f"  - {col}: {why}")

    X = df[features].astype(str)
    y = df[TARGET].astype(int).to_numpy()

    # 2. Check the app's values exist in the real data ----------------------
    print("\nChecking app values against the dataset...")
    problems = 0
    for f in features:
        data_vals = set(X[f].unique())
        app_vals = {str(v) for v in APP_VALUES[f]}
        unseen = sorted(app_vals - data_vals)
        if unseen:
            problems += 1
            print(f"  NOTE {f}: app can produce {unseen}, but the data only has {sorted(data_vals)}")
    print("  All app values found in the data." if not problems
          else f"  {problems} feature(s) have values the data lacks; the app uses the nearest known band for those.")

    # 3. Split -------------------------------------------------------------
    X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=SEED)
    print(f"\nSplit: train {len(X_train):,} | validation {len(X_val):,} | test {len(X_test):,}")

    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False, categories="auto")
    encoder.fit(X_train)
    Xtr, Xva, Xte = encoder.transform(X_train), encoder.transform(X_val), encoder.transform(X_test)

    # 4. Train -------------------------------------------------------------
    pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    model = xgb.XGBClassifier(
        n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
        min_child_weight=2, scale_pos_weight=pos_weight, eval_metric="aucpr",
        tree_method="hist", random_state=SEED, n_jobs=-1,
    )
    model.fit(Xtr, y_train, eval_set=[(Xva, y_val)], verbose=False)

    baseline = LogisticRegression(class_weight="balanced", max_iter=3000)
    baseline.fit(Xtr, y_train)

    # 5. Threshold on validation, 6. evaluate on test ----------------------
    xgb_thr = choose_threshold(y_val, model.predict_proba(Xva)[:, 1])
    lr_thr = choose_threshold(y_val, baseline.predict_proba(Xva)[:, 1])
    xgb_metrics = evaluate("XGBoost", y_test, model.predict_proba(Xte)[:, 1], xgb_thr)
    lr_metrics = evaluate("Logistic Regression (baseline)", y_test, baseline.predict_proba(Xte)[:, 1], lr_thr)

    # 7. Which features matter (mean |SHAP| per original feature) -----------
    contribs = model.get_booster().predict(xgb.DMatrix(Xte), pred_contribs=True)[:, :-1]
    importance = {name: float(np.abs(contribs[:, a:b].sum(axis=1)).mean())
                  for name, a, b in feature_slices(encoder, features)}
    top = sorted(importance.items(), key=lambda kv: -kv[1])
    print("\nFeatures that drive fraud scores most (mean |SHAP|):")
    for name, val in top[:10]:
        print(f"  {name:22s} {val:.3f}")

    # Save -----------------------------------------------------------------
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    version = f"xgb{suffix.replace('_', '-')}-{date.today().isoformat()}"
    model_file = out / f"fraud_model{suffix}.joblib"
    metrics_file = out / f"fraud_metrics{suffix}.json"
    joblib.dump({"encoder": encoder, "model": model, "threshold": xgb_thr,
                 "features": features, "version": version}, model_file)
    report = {
        "version": version,
        "dataset": {"rows": int(len(df)), "fraud": int(y.sum()), "fraud_rate": round(float(y.mean()), 4)},
        "split": {"train": len(X_train), "validation": len(X_val), "test": len(X_test)},
        "features": features,
        "excluded": EXCLUDED,
        "calendar_columns_used": not args.no_calendar,
        "threshold_rule": f"best F1 on validation with recall >= {MIN_RECALL}",
        "xgboost": xgb_metrics,
        "baseline_logistic_regression": lr_metrics,
        "feature_importance_mean_abs_shap": {k: round(v, 4) for k, v in top},
    }
    metrics_file.write_text(json.dumps(report, indent=2))

    print(f"\nSaved model to   {model_file}")
    print(f"Saved metrics to {metrics_file}")
    print(f"\nThreshold for this model:  FRAUD_RISK_THRESHOLD={xgb_thr:.4f}")
    if args.no_calendar:
        print("\nTo use this model in the app, copy it over the main one:")
        print("  Copy-Item models\\fraud_model_no_calendar.joblib models\\fraud_model.joblib")
        print("  Copy-Item models\\fraud_metrics_no_calendar.json models\\fraud_metrics.json")
        print("and set FRAUD_RISK_THRESHOLD in .env to the value above.")


if __name__ == "__main__":
    main()
