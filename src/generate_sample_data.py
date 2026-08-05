"""
generate_sample_data.py

Generates a synthetic dataset that mirrors the structure and statistical
patterns of the popular "Telco Customer Churn" dataset from Kaggle
(https://www.kaggle.com/datasets/blastchar/telco-customer-churn).

WHY THIS FILE EXISTS:
This project is designed to work directly with the real Kaggle CSV.
If you have downloaded it, place it at data/telco_churn.csv and you
don't need this script at all.

If you don't have it yet (or just want to test the pipeline quickly),
run this script to generate a realistic stand-in dataset with the same
columns, so the rest of the pipeline (preprocessing/train/predict) runs
end-to-end without any external download.

Usage:
    python src/generate_sample_data.py
"""

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
N = 7043  # same size as the real Telco dataset


def generate():
    customer_id = [f"{RNG.integers(1000,9999)}-{''.join(RNG.choice(list('ABCDEFGHIJ'), 5))}" for _ in range(N)]

    gender = RNG.choice(["Male", "Female"], N)
    senior_citizen = RNG.choice([0, 1], N, p=[0.84, 0.16])
    partner = RNG.choice(["Yes", "No"], N, p=[0.48, 0.52])
    dependents = RNG.choice(["Yes", "No"], N, p=[0.3, 0.7])

    tenure = RNG.integers(0, 73, N)  # months

    phone_service = RNG.choice(["Yes", "No"], N, p=[0.9, 0.1])
    multiple_lines = np.where(
        phone_service == "No", "No phone service",
        RNG.choice(["Yes", "No"], N)
    )

    internet_service = RNG.choice(["DSL", "Fiber optic", "No"], N, p=[0.34, 0.44, 0.22])

    def dep_internet(col_pyes=0.4):
        return np.where(
            internet_service == "No", "No internet service",
            RNG.choice(["Yes", "No"], N, p=[col_pyes, 1 - col_pyes])
        )

    online_security = dep_internet(0.35)
    online_backup = dep_internet(0.4)
    device_protection = dep_internet(0.4)
    tech_support = dep_internet(0.35)
    streaming_tv = dep_internet(0.45)
    streaming_movies = dep_internet(0.45)

    contract = RNG.choice(["Month-to-month", "One year", "Two year"], N, p=[0.55, 0.21, 0.24])
    paperless_billing = RNG.choice(["Yes", "No"], N, p=[0.59, 0.41])
    payment_method = RNG.choice(
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        N, p=[0.34, 0.23, 0.22, 0.21]
    )

    base_charge = np.where(internet_service == "Fiber optic", 70, np.where(internet_service == "DSL", 45, 20))
    extra = (
        (online_security == "Yes").astype(int) * 5
        + (online_backup == "Yes").astype(int) * 5
        + (device_protection == "Yes").astype(int) * 5
        + (tech_support == "Yes").astype(int) * 5
        + (streaming_tv == "Yes").astype(int) * 8
        + (streaming_movies == "Yes").astype(int) * 8
        + (phone_service == "Yes").astype(int) * 5
    )
    monthly_charges = np.round(base_charge + extra + RNG.normal(0, 5, N), 2)
    monthly_charges = np.clip(monthly_charges, 18, 120)

    total_charges = np.round(monthly_charges * tenure + RNG.normal(0, 20, N), 2)
    total_charges = np.clip(total_charges, 0, None)
    # Mimic real dataset quirk: brand-new customers (tenure=0) have blank TotalCharges
    total_charges_str = np.where(tenure == 0, "", total_charges.astype(str))

    # --- Build churn probability from realistic risk factors ---
    risk = np.zeros(N)
    risk += (contract == "Month-to-month") * 0.35
    risk += (contract == "One year") * 0.08
    risk += (internet_service == "Fiber optic") * 0.20
    risk += (payment_method == "Electronic check") * 0.15
    risk += (tech_support == "No") * 0.10
    risk += (online_security == "No") * 0.08
    risk += (senior_citizen == 1) * 0.08
    risk += (partner == "No") * 0.05
    risk -= (tenure / 72) * 0.35  # longer tenure -> less churn
    risk += RNG.normal(0, 0.08, N)

    churn_prob = 1 / (1 + np.exp(-(risk * 5 - 3.0)))  # squash to [0,1], calibrated to ~26% churn rate
    churn = np.where(RNG.random(N) < churn_prob, "Yes", "No")

    df = pd.DataFrame({
        "customerID": customer_id,
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges_str,
        "Churn": churn,
    })
    return df


if __name__ == "__main__":
    df = generate()
    out_path = "data/telco_churn.csv"
    df.to_csv(out_path, index=False)
    print(f"Sample dataset generated: {out_path}  ({len(df)} rows)")
    print(df["Churn"].value_counts(normalize=True))
