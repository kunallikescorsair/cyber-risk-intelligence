import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
)
from xgboost import XGBClassifier

from src.evaluation.classification_metrics import (
    evaluate_classifier,
    select_threshold,
)
from src.features.preprocessing import (
    build_preprocessor,
    prepare_features,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "classification"

SEED = 42
TARGET = "review_required"
MINIMUM_PRECISION = 0.35


def build_models(y_train: np.ndarray) -> dict:
    positives = int(np.sum(y_train == 1))
    negatives = int(np.sum(y_train == 0))

    if positives == 0 or negatives == 0:
        raise ValueError("Both training classes are required.")

    positive_weight = negatives / positives

    return {
        "dummy": DummyClassifier(
            strategy="prior",
        ),
        "logistic_regression": LogisticRegression(
            alpha=1.0,
            max_iter=1000,
            class_weight="balanced",
            random_state=SEED,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            random_state=SEED,
            n_jobs=4,
        ),
        "xgboost": XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=positive_weight,
            objective="binary:logistic",
            eval_metric="aucpr",
            tree_method="hist",
            random_state=SEED,
            n_jobs=4,
        ),
    }


def save_evaluation_plots(
    y_true: np.ndarray,
    predictions: dict[str, np.ndarray],
    selected_model: str,
    threshold: float,
) -> None:
    # Precision-recall curve.
    _, ax = plt.subplots(figsize=(9, 6))

    for name, probabilities in predictions.items():
        PrecisionRecallDisplay.from_predictions(
            y_true,
            probabilities,
            name=name,
            ax=ax,
        )

    ax.axhline(
        y_true.mean(),
        linestyle="--",
        color="grey",
        label="Positive class prevalence",
    )

    ax.set_title("Validation Precision-Recall Curves")
    ax.legend()

    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "precision_recall_curves.png",
        dpi=150,
    )
    plt.close()

    # ROC curve.
    _, ax = plt.subplots(figsize=(9, 6))

    for name, probabilities in predictions.items():
        RocCurveDisplay.from_predictions(
            y_true,
            probabilities,
            name=name,
            ax=ax,
        )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="grey",
    )

    ax.set_title("Validation ROC Curves")

    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "roc_curves.png",
        dpi=150,
    )
    plt.close()

    # Selected model confusion matrix.
    selected_predictions = (predictions[selected_model] >= threshold).astype(int)

    ConfusionMatrixDisplay.from_predictions(
        y_true,
        selected_predictions,
        labels=[0, 1],
        display_labels=["Confirmed", "Requires Review"],
        cmap="Blues",
    )

    plt.title(f"Confusion Matrix: {selected_model}")
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "confusion_matrix.png",
        dpi=150,
    )
    plt.close()


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(
        DATA_DIR / "train.csv",
        dtype={"cvss_version": "string"},
    )

    validation = pd.read_csv(
        DATA_DIR / "validation.csv",
        dtype={"cvss_version": "string"},
    )

    y_train = train[TARGET].to_numpy(dtype=int)
    y_validation = validation[TARGET].to_numpy(dtype=int)

    print("Training supervised review classifiers...")
    print(f"Training findings: {len(train):,}")
    print(f"Validation findings: {len(validation):,}")
    print(f"Training review rate: {y_train.mean():.2%}")

    # Fit preprocessing only on training data.
    preprocessor = build_preprocessor()

    x_train = preprocessor.fit_transform(prepare_features(train))

    x_validation = preprocessor.transform(prepare_features(validation))

    models = build_models(y_train)

    results = {}
    predictions = {}

    print("\nVALIDATION MODEL COMPARISON")
    print("-" * 85)

    print(
        f"{'Model':<24}{'AP':>9}{'ROC-AUC':>10}{'Precision':>11}{'Recall':>9}{'F1':>9}"
    )

    for name, model in models.items():
        model.fit(x_train, y_train)

        probabilities = model.predict_proba(x_validation)[:, 1]

        predictions[name] = probabilities

        metrics = evaluate_classifier(
            y_validation,
            probabilities,
        )

        results[name] = metrics

        print(
            f"{name:<24}"
            f"{metrics['average_precision']:>9.4f}"
            f"{metrics['roc_auc']:>10.4f}"
            f"{metrics['precision']:>11.4f}"
            f"{metrics['recall']:>9.4f}"
            f"{metrics['f1']:>9.4f}"
        )

    # Rank candidates by threshold-independent AP.
    candidates = sorted(
        [name for name in models if name != "dummy"],
        key=lambda name: results[name]["average_precision"],
        reverse=True,
    )

    selected_model = None
    optimised_metrics = None

    for name in candidates:
        if results[name]["average_precision"] <= results["dummy"]["average_precision"]:
            continue

        try:
            candidate_metrics = select_threshold(
                y_validation,
                predictions[name],
                minimum_precision=MINIMUM_PRECISION,
            )
        except ValueError:
            continue

        selected_model = name
        optimised_metrics = candidate_metrics
        break

    if selected_model is None or optimised_metrics is None:
        raise RuntimeError("No classifier satisfies the validation criteria.")

    selected_threshold = optimised_metrics["threshold"]

    print(f"\nSelected model: {selected_model}")
    print(f"Selected threshold: {selected_threshold:.2f}")

    print("\nOPTIMISED VALIDATION METRICS")
    print("-" * 40)

    for metric, value in optimised_metrics.items():
        if isinstance(value, (float, int)):
            print(f"{metric:<22} {value:.4f}")

    print("\nConfusion matrix:")

    for name, count in optimised_metrics["confusion_matrix"].items():
        print(f"{name:<22} {count:,}")

    # Save selected classifier and preprocessing.
    artifact = {
        "model": models[selected_model],
        "preprocessor": preprocessor,
        "selected_model": selected_model,
        "threshold": selected_threshold,
        "model_version": "review-classifier-v1",
    }

    joblib.dump(
        artifact,
        MODEL_DIR / "review_classifier.joblib",
    )

    # Save validation predictions.
    validation_output = validation[
        [
            "finding_id",
            "engagement_id",
            TARGET,
        ]
    ].copy()

    validation_output["review_probability"] = predictions[selected_model]

    validation_output["review_flag"] = (
        validation_output["review_probability"] >= selected_threshold
    ).astype(int)

    validation_output.to_csv(
        OUTPUT_DIR / "validation_predictions.csv",
        index=False,
    )

    # Save evaluation results.
    report = {
        "selected_model": selected_model,
        "selected_threshold": selected_threshold,
        "minimum_precision": MINIMUM_PRECISION,
        "training_findings": len(train),
        "validation_findings": len(validation),
        "training_review_rate": float(y_train.mean()),
        "validation_review_rate": float(y_validation.mean()),
        "default_threshold_metrics": results,
        "optimised_metrics": optimised_metrics,
    }

    with (OUTPUT_DIR / "validation_metrics.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(report, file, indent=2)

    save_evaluation_plots(
        y_validation,
        predictions,
        selected_model,
        selected_threshold,
    )

    print("\nClassifier training completed successfully.")
    print(f"Model saved to: {MODEL_DIR / 'review_classifier.joblib'}")
    print(f"Reports saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
