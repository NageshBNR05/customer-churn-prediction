"""
train.py

Trains and compares three models (Logistic Regression, Random Forest,
XGBoost) for churn prediction, handling class imbalance, and saves the
best-performing pipeline (preprocessing + model bundled together) to
models/churn_model.pkl

Usage:
    python src/train.py
"""

import sys
import os
sys.path.append(os.path.dirname(__file__))

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, f1_score, roc_auc_score, RocCurveDisplay
)
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

from preprocessing import build_preprocessor, get_train_test_split

DATA_PATH = "data/telco_churn.csv"
MODEL_PATH = "models/churn_model.pkl"


def evaluate(name, pipe, X_test, y_test, results):
    y_pred = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1]

    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)

    print(f"\n{'='*50}\n{name}\n{'='*50}")
    print(classification_report(y_test, y_pred, target_names=["No Churn", "Churn"]))
    print(f"ROC-AUC: {auc:.4f}")

    results.append({"model": name, "f1": f1, "roc_auc": auc, "pipeline": pipe})
    return y_proba


def main():
    if not os.path.exists(DATA_PATH):
        print(f"'{DATA_PATH}' not found.")
        print("Either download the real dataset from Kaggle "
              "(https://www.kaggle.com/datasets/blastchar/telco-customer-churn) "
              "and place it there, or run: python src/generate_sample_data.py")
        return

    X_train, X_test, y_train, y_test = get_train_test_split(DATA_PATH)
    preprocessor = build_preprocessor()

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=8, class_weight="balanced",
            random_state=42, n_jobs=-1
        ),
    }

    if HAS_XGB:
        models["XGBoost"] = XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
            random_state=42, eval_metric="logloss"
        )
    else:
        print("xgboost not installed — skipping it. Run: pip install xgboost")

    results = []
    plt.figure(figsize=(7, 6))

    for name, model in models.items():
        pipe = Pipeline(steps=[("preprocess", preprocessor), ("model", model)])
        pipe.fit(X_train, y_train)
        evaluate(name, pipe, X_test, y_test, results)
        RocCurveDisplay.from_estimator(pipe, X_test, y_test, name=name, ax=plt.gca())

    plt.title("ROC Curve Comparison")
    plt.tight_layout()
    os.makedirs("models", exist_ok=True)
    plt.savefig("models/roc_comparison.png", dpi=120)
    print("\nSaved ROC comparison plot -> models/roc_comparison.png")

    # Pick best model by F1 (better than accuracy for imbalanced churn data)
    best = max(results, key=lambda r: r["f1"])
    joblib.dump(best["pipeline"], MODEL_PATH)

    print(f"\n{'='*50}")
    print(f"BEST MODEL: {best['model']}  (F1={best['f1']:.4f}, ROC-AUC={best['roc_auc']:.4f})")
    print(f"Saved to {MODEL_PATH}")
    print(f"{'='*50}")

    # Save a summary table too, handy for the README
    summary = pd.DataFrame(
        [{"Model": r["model"], "F1-score": round(r["f1"], 4), "ROC-AUC": round(r["roc_auc"], 4)} for r in results]
    )
    summary.to_csv("models/results_summary.csv", index=False)
    print("\n", summary.to_string(index=False))


if __name__ == "__main__":
    main()
