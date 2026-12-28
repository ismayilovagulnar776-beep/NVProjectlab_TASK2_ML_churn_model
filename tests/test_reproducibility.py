import numpy as np

from src.features import create_features, build_model_pipeline


def test_model_predictions_are_reproducible(synthetic_telco_df):
    df = create_features(synthetic_telco_df)

    X = df.drop(columns=["Churn", "customerID"])
    y = df["Churn"]

    model_1 = build_model_pipeline()
    model_2 = build_model_pipeline()

    model_1.fit(X, y)
    model_2.fit(X, y)

    predictions_1 = model_1.predict_proba(X)
    predictions_2 = model_2.predict_proba(X)

    assert np.allclose(predictions_1, predictions_2)
