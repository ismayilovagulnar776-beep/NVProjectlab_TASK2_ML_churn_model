from pathlib import Path
import json

import joblib
import numpy as np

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
    Evaluate the saved churn model on the test dataset.
    """

    project_root = Path(__file__).resolve().parent.parent

    model_path = project_root / "models" / "telco_churn_final_model.joblib"

    reports_dir = project_root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    if not model_path.exists():
        raise FileNotFoundError(
            "Model not found. Run python -m src.train first."
        )

    # Load model and threshold.
    artifact = joblib.load(model_path)

    model = artifact["model"]
    threshold = artifact["threshold"]

    # Load the same dataset and create the test split.
    df = load_data()
    X_train, X_test, y_train, y_test = prepare_data(df)

    # Predict probabilities.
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

    # Calculate metrics.
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(
            y_test, y_pred, pos_label="Yes", zero_division=0
        )),
        "recall": float(recall_score(
            y_test, y_pred, pos_label="Yes", zero_division=0
        )),
        "f1_score": float(f1_score(
            y_test, y_pred, pos_label="Yes", zero_division=0
        )),
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
        "threshold": float(threshold)
    }

    # Save metrics.
    metrics_path = reports_dir / "metrics.json"

    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    # Print evaluation results.
    print("\nFinal Model Evaluation")
    print("----------------------")

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        y_pred,
        labels=["No", "Yes"],
        zero_division=0
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(
        y_test,
        y_pred,
        labels=["No", "Yes"]
    ))

    print("\nMetrics saved to:", metrics_path)

    return metrics


if __name__ == "__main__":
    evaluate_model()

