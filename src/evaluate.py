from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

from src.data import load_data, prepare_data


def evaluate_model():
    """
    Evaluate the saved churn model.
    Save evaluation metrics, predictions and confusion matrix.
    """

    project_root = Path(__file__).resolve().parent.parent

    model_path = (
        project_root
        / "models"
        / "telco_churn_final_model.joblib"
    )

    reports_dir = project_root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    if not model_path.exists():
        raise FileNotFoundError(
            "Model not found. Run python -m src.train first."
        )

    # Load trained model and threshold.
    artifact = joblib.load(model_path)

    model = artifact["model"]
    threshold = artifact["threshold"]

    # Load dataset and recreate the test split.
    df = load_data()
    X_train, X_test, y_train, y_test = prepare_data(df)

    # Predict churn probabilities.
    probabilities = model.predict_proba(X_test)

    positive_class_index = list(
        model.named_steps["classifier"].classes_
    ).index("Yes")

    y_proba = probabilities[:, positive_class_index]

    # Apply optimized threshold.
    y_pred = np.where(
        y_proba >= threshold,
        "Yes",
        "No"
    )

    # Calculate evaluation metrics.
    metrics = {
        "accuracy": float(
            accuracy_score(y_test, y_pred)
        ),
        "precision": float(
            precision_score(
                y_test,
                y_pred,
                pos_label="Yes",
                zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y_test,
                y_pred,
                pos_label="Yes",
                zero_division=0
            )
        ),
        "f1_score": float(
            f1_score(
                y_test,
                y_pred,
                pos_label="Yes",
                zero_division=0
            )
        ),
        "roc_auc": float(
            roc_auc_score(y_test, y_proba)
        ),
        "threshold": float(threshold)
    }

    # Save metrics to JSON.
    metrics_path = reports_dir / "metrics.json"

    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    # Save individual test predictions.
    predictions = pd.DataFrame({
        "customerID": df.loc[X_test.index, "customerID"].values,
        "Actual_Churn": y_test.values,
        "Predicted_Churn": y_pred,
        "Churn_Probability": y_proba
    })

    predictions_path = reports_dir / "predictions.csv"
    predictions.to_csv(predictions_path, index=False)

    # Save confusion matrix.
    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=["No", "Yes"]
    )

    confusion_df = pd.DataFrame(
        cm,
        index=["Actual_No", "Actual_Yes"],
        columns=["Predicted_No", "Predicted_Yes"]
    )

    confusion_path = reports_dir / "confusion_matrix.csv"
    confusion_df.to_csv(confusion_path)

    # Print evaluation results.
    print("\nFinal Model Evaluation")
    print("----------------------")

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            labels=["No", "Yes"],
            zero_division=0
        )
    )

    print("\nConfusion Matrix:")
    print(confusion_df)

    print("\nGenerated files:")
    print(metrics_path)
    print(predictions_path)
    print(confusion_path)

    return metrics


if __name__ == "__main__":
    evaluate_model()
