import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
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
    """Create additional features for churn prediction."""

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
    """Build numerical and categorical preprocessing pipelines."""

    if X is None:
        numeric_features = None
        categorical_features = None
    else:
        numeric_features = X.select_dtypes(
            include=["number"]
        ).columns.tolist()

        categorical_features = X.select_dtypes(
            include=["object", "category", "str"]
        ).columns.tolist()

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    transformers = []

    if numeric_features is not None:
        if numeric_features:
            transformers.append(
                ("num", numeric_transformer, numeric_features)
            )

        if categorical_features:
            transformers.append(
                ("cat", categorical_transformer, categorical_features)
            )

    else:
        from sklearn.compose import make_column_selector

        transformers = [
            (
                "num",
                numeric_transformer,
                make_column_selector(dtype_include=np.number)
            ),
            (
                "cat",
                categorical_transformer,
                make_column_selector(
                    dtype_include=["object", "category", "str"]
                )
            )
        ]

    return ColumnTransformer(transformers=transformers)


def build_model_pipeline(X=None):
    """Build preprocessing and Logistic Regression pipeline."""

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
