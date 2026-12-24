"""Load the Telco churn data and hold out a test set."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

PATH = Path(__file__).parent.parent / "data" / "telco_churn.csv"
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
]


def clean(frame: pd.DataFrame) -> pd.DataFrame:
    """Return the model's input columns with consistent types. Used for training and for serving."""
    features = frame[NUMERIC + CATEGORICAL].copy()
    # TotalCharges is blank for customers in their first month, who have not been billed yet.
    features[NUMERIC] = features[NUMERIC].apply(pd.to_numeric, errors="coerce").fillna(0.0).astype(float)
    features[CATEGORICAL] = features[CATEGORICAL].astype(str)
    return features


def load(path: Path = PATH) -> tuple[pd.DataFrame, pd.Series]:
    frame = pd.read_csv(path)
    return clean(frame), (frame["Churn"] == "Yes").astype(int)


def split():
    features, target = load()
    return train_test_split(features, target, test_size=0.2, random_state=42, stratify=target)
