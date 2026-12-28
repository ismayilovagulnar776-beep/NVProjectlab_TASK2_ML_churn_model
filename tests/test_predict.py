import joblib

from src.features import create_features, build_model_pipeline
from src.predict import predict_churn


def test_predict_churn_returns_predictions(tmp_path, synthetic_telco_df):
    df = create_features(synthetic_telco_df)

    X = df.drop(columns=["Churn", "customerID"])
    y = df["Churn"]

    model = build_model_pipeline()
    model.fit(X, y)

    model_path = tmp_path / "test_model.joblib"
    joblib.dump(model, model_path)

    customer_data = synthetic_telco_df.drop(
        columns=["Churn", "customerID"]
    ).head(5)

    predictions = predict_churn(
        customer_data,
        model_path=model_path
    )

    assert len(predictions) == 5
    assert predictions is not None
