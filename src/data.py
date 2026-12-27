from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.features import create_features


RANDOM_STATE = 42

DATA_FILE = "WA_Fn-UseC_-Telco-Customer-Churn.csv"


def load_data(file_path=None):
    """
    Load and clean the Telco Customer Churn dataset.
    """

    project_root = Path(__file__).resolve().parent.parent

    if file_path is None:
        possible_paths = [
            project_root / "data" / DATA_FILE,
            project_root / DATA_FILE,
        ]

        file_path = next(
            (path for path in possible_paths if path.exists()),
            None
        )

    if file_path is None:
        raise FileNotFoundError(
            f"{DATA_FILE} was not found. "
            "Place the dataset inside the data/ folder."
        )

    df = pd.read_csv(file_path)

    required_columns = ["customerID", "Churn", "TotalCharges"]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(f"Missing required column: {column}")

    # Convert TotalCharges to numeric.
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"].astype(str).str.strip(),
        errors="coerce"
    )

    # Missing TotalCharges values belong to zero-tenure customers.
    df["TotalCharges"] = df["TotalCharges"].fillna(0)

    # Create engineered features.
    df = create_features(df)

    return df


def prepare_data(df, test_size=0.2):
    """
    Separate features and target, then create stratified train/test sets.
    """

    X = df.drop(columns=["Churn", "customerID"])
    y = df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=RANDOM_STATE,
        stratify=y
    )

    return X_train, X_test, y_train, y_test

