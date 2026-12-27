from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np

from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    confusion_matrix
)

from src.data import load_data, prepare_data


def create_model_plots():
    """
    Generate evaluation plots for the final churn model.
    """

    project_root = Path(__file__).resolve().parent.parent

    model_path = project_root / "models" / "telco_churn_final_model.joblib"

    figures_dir = project_root / "reports" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    if not model_path.exists():
        raise FileNotFoundError(
            "Model not found. Run python -m src.train first."
        )

    artifact = joblib.load(model_path)

    model = artifact["model"]
    threshold = artifact["threshold"]

    df = load_data()
    X_train, X_test, y_train, y_test = prepare_data(df)

    probabilities = model.predict_proba(X_test)

    positive_class_index = list(
        model.named_steps["classifier"].classes_
    ).index("Yes")

    y_proba = probabilities[:, positive_class_index]

    y_pred = np.where(
        y_proba >= threshold,
        "Yes",
        "No"
    )

    # Confusion Matrix.
    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=["No", "Yes"]
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["No", "Yes"]
    )

    display.plot(cmap="Blues")
    plt.title("Confusion Matrix - Telco Churn Model")
    plt.tight_layout()
    plt.savefig(
        figures_dir / "confusion_matrix.png",
        dpi=300
    )
    plt.close()

    # ROC Curve.
    RocCurveDisplay.from_predictions(
        y_test,
        y_proba,
        pos_label="Yes"
    )

    plt.title("ROC Curve - Telco Churn Model")
    plt.tight_layout()
    plt.savefig(
        figures_dir / "roc_curve.png",
        dpi=300
    )
    plt.close()

    # Logistic Regression coefficients.
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    feature_names = preprocessor.get_feature_names_out()
    coefficients = classifier.coef_[0]

    positive_indices = np.argsort(coefficients)[-10:]
    negative_indices = np.argsort(coefficients)[:10]

    fig, axes = plt.subplots(1, 2, figsize=(15, 7))

    axes[0].barh(
        feature_names[positive_indices],
        coefficients[positive_indices]
    )
    axes[0].set_title("Features Associated with Higher Churn")
    axes[0].set_xlabel("Coefficient")

    axes[1].barh(
        feature_names[negative_indices],
        coefficients[negative_indices]
    )
    axes[1].set_title("Features Associated with Lower Churn")
    axes[1].set_xlabel("Coefficient")

    plt.tight_layout()
    plt.savefig(
        figures_dir / "feature_coefficients.png",
        dpi=300
    )
    plt.close()

    print("Plots saved to:", figures_dir)


if __name__ == "__main__":
    create_model_plots()

