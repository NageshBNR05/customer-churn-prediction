"""
predict.py

Load the saved model pipeline and predict churn probability for new
customer(s).

Usage:
    python src/predict.py                      # runs a demo example
    python src/predict.py --csv new_data.csv    # batch predict from CSV
"""

import argparse
import joblib
import pandas as pd

MODEL_PATH = "models/churn_model.pkl"

DEMO_CUSTOMER = {
    "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
    "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
    "StreamingMovies": "Yes", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 95.0, "TotalCharges": 190.0,
}


def predict(df: pd.DataFrame, model_path: str = MODEL_PATH) -> pd.DataFrame:
    pipe = joblib.load(model_path)
    proba = pipe.predict_proba(df)[:, 1]
    pred = pipe.predict(df)
    out = df.copy()
    out["churn_probability"] = proba.round(4)
    out["churn_prediction"] = ["Yes" if p == 1 else "No" for p in pred]
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default=None, help="Path to CSV of new customers")
    args = parser.parse_args()

    if args.csv:
        df = pd.read_csv(args.csv)
    else:
        df = pd.DataFrame([DEMO_CUSTOMER])
        print("No --csv provided, running on a demo customer:\n")

    result = predict(df)
    print(result[["churn_probability", "churn_prediction"]].to_string(index=False))


if __name__ == "__main__":
    main()
