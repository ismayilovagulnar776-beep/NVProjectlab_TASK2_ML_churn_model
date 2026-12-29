from pathlib import Path
import json
import os
import warnings

# Hide long FutureWarning messages (also in parallel worker processes)
os.environ["PYTHONWARNINGS"] = "ignore::FutureWarning"
warnings.filterwarnings("ignore", category=FutureWarning)

import joblib
import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict
)
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    precision_recall_curve,
    make_scorer,
    f1_score
)

from src.data import load_data, prepare_data
from src.features import build_preprocessing_pipeline


RANDOM_STATE = 42
N_SPLITS = 5


def train_model():

    project_root = Path(__file__).resolve().parent.parent

    models_dir = project_root / "models"
    reports_dir = project_root / "reports"

    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Load and prepare data
    df = load_data()
    X_train, X_test, y_train, y_test = prepare_data(df)

    # Preprocessing
    preprocessor = build_preprocessing_pipeline(X_train)

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE
        ))
    ])

    # Cross-validation
    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    # Hyperparameter grid
    param_grid = {
        "classifier__C": [0.01, 0.1, 1, 10, 100],
        "classifier__class_weight": [None, "balanced"]
    }

    # Correct F1 scorer: positive class is "Yes"
    f1_scorer = make_scorer(
        f1_score,
        pos_label="Yes"
    )

    # GridSearchCV
    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring=f1_scorer,
        cv=cv,
        n_jobs=-1,
        verbose=1,
        error_score="raise"
    )

    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_

    # Out-of-fold probability predictions
    cv_probabilities = cross_val_predict(
        best_model,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=-1
    )

    # Get probability column for "Yes"
    positive_class_index = list(
        best_model.named_steps["classifier"].classes_
    ).index("Yes")

    y_proba_cv = cv_probabilities[:, positive_class_index]

    # Find optimal threshold
    precision, recall, thresholds = precision_recall_curve(
        y_train,
        y_proba_cv,
        pos_label="Yes"
    )

    f1_scores = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-10)
    )

    best_threshold_index = np.argmax(f1_scores)

    optimal_threshold = float(
        thresholds[best_threshold_index]
    )

    # Save model
    model_artifact = {
        "model": best_model,
        "threshold": optimal_threshold
    }

    model_path = models_dir / "telco_churn_final_model.joblib"
    joblib.dump(model_artifact, model_path)

    # Save training results
    training_results = {
        "best_parameters": grid_search.best_params_,
        "best_cv_f1": float(grid_search.best_score_),
        "optimal_threshold": optimal_threshold,
        "training_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "cv_folds": N_SPLITS
    }

    results_path = reports_dir / "training_results.json"

    with open(results_path, "w", encoding="utf-8") as file:
        json.dump(training_results, file, indent=4)

    print("\nModel training completed!")
    print("-------------------------")
    print("Best parameters:", grid_search.best_params_)
    print(f"Best CV F1-score: {grid_search.best_score_:.4f}")
    print(f"Optimal threshold: {optimal_threshold:.4f}")
    print("Model saved to:", model_path)
    print("Training results saved to:", results_path)

    return best_model, optimal_threshold, X_test, y_test


if __name__ == "__main__":
    train_model()
