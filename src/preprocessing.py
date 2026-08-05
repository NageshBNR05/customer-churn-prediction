"""
preprocessing.py

Cleans the raw Telco churn CSV and returns train/test splits ready for
modeling. Also exposes a `build_preprocessor()` function returning a
scikit-learn ColumnTransformer, so preprocessing can be embedded inside
a single sklearn Pipeline (avoids train/test leakage).
"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "Churn"
ID_COL = "customerID"

NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]

CATEGORICAL_COLS = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]


def load_and_clean(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    # TotalCharges is stored as string in the real dataset and has blanks
    # for brand-new customers (tenure = 0) -> coerce to numeric, fill with 0
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0)

    # Drop ID column, drop exact duplicates
    df = df.drop(columns=[ID_COL], errors="ignore")
    df = df.drop_duplicates()

    # Target to binary
    df[TARGET] = df[TARGET].map({"Yes": 1, "No": 0})

    return df


def build_preprocessor() -> ColumnTransformer:
    numeric_pipe = Pipeline(steps=[("scale", StandardScaler())])
    categorical_pipe = Pipeline(
        steps=[("onehot", OneHotEncoder(handle_unknown="ignore", drop="if_binary"))]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_COLS),
            ("cat", categorical_pipe, CATEGORICAL_COLS),
        ]
    )
    return preprocessor


def get_train_test_split(path: str, test_size: float = 0.2, random_state: int = 42):
    df = load_and_clean(path)
    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_train, X_test, y_train, y_test
