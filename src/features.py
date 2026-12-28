import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


RANDOM_STATE = 42


SERVICE_COLUMNS = [
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies"
]


def create_features(df):
    """
    Create additional features used in the churn prediction project.
    """
    df = df.copy()

    available_service_columns = [
        col for col in SERVICE_COLUMNS if col in df.columns
    ]

    df["TotalServices"] = (
        df[available_service_columns] == "Yes"
    ).sum(axis=1)

    df["TenureGroup"] = pd.cut(
        df["tenure"],
        bins=[-1, 12, 24, 48, 72],
        labels=[
            "0-12 months",
            "13-24 months",
            "25-48 months",
            "49-72 months"
        ]
    )

    df["AverageMonthlySpend"] = (
        df["TotalCharges"] /
        df["tenure"].replace(0, np.nan)
    )

    return df


def build_preprocessing_pipeline(X=None):
    """
    Build numerical and categorical preprocessing pipelines.
    Supports both provided X and dynamic column selection.
    """

    if X is not None:
        numeric_features = X.select_dtypes(
            include=["number"]
        ).columns.tolist()

        categorical_features = X.select_dtypes(
            include=["object", "category", "str"]
        ).columns.tolist()
    else:
        numeric_features = make_column_selector(
            dtype_include=np.number
        )

        categorical_features = make_column_selector(
            dtype_exclude=np.number
        )

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features)
        ]
    )

    return preprocessor


def build_model_pipeline(X=None):
    """
    Build the complete preprocessing and Logistic Regression pipeline.
    """

    preprocessor = build_preprocessing_pipeline(X)

    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            C=0.01,
            class_weight="balanced",
            max_iter=1000,
            random_state=RANDOM_STATE
        ))
    ])

    return model
