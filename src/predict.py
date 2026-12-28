from pathlib import Path

import joblib
import pandas as pd

from src.features import create_features


def predict_churn(customer_data, model_path=None):
    """
    Predict churn for one or multiple customers.
    Supports both a saved Pipeline and a model artifact dictionary.
    """

    project_root = Path(__file__).resolve().parent.parent

    if model_path is None:
        model_path = (
            project_root
            / "models"
            / "telco_churn_final_model.joblib"
        )

    model_path = Path(model_path)

    if not model_path.exists():
        raise FileNotFoundError(
            "Model not found. Run python -m src.train first."
        )

    artifact = joblib.load(model_path)

    # Support both artifact formats.
    if isinstance(artifact, dict):
        model = artifact["model"]
        threshold = artifact.get("threshold", 0.5)
    else:
        model = artifact
        threshold = 0.5

    # Accept dictionary or DataFrame.
    if isinstance(customer_data, dict):
        customer_data = pd.DataFrame([customer_data])

    if not isinstance(customer_data, pd.DataFrame):
        raise TypeError(
            "customer_data must be a dictionary or pandas DataFrame."
        )

    customer_data = customer_data.copy()

    customer_data = customer_data.drop(
        columns=["Churn", "customerID"],
        errors="ignore"
    )

    customer_data = create_features(customer_data)

    probabilities = model.predict_proba(customer_data)

    classifier = model.named_steps["classifier"]

    positive_class_index = list(
        classifier.classes_
    ).index("Yes")

    churn_probabilities = probabilities[:, positive_class_index]

    predictions = [
        "Yes" if probability >= threshold else "No"
        for probability in churn_probabilities
    ]

    return pd.DataFrame({
        "Churn_Probability": churn_probabilities,
        "Predicted_Churn": predictions
    })


if __name__ == "__main__":
    from src.data import load_data, prepare_data

    df = load_data()

    X_train, X_test, y_train, y_test = prepare_data(df)

    example_customer = X_test.iloc[[0]]

    result = predict_churn(example_customer)

    print("Example Customer Prediction:")
    print(result)
