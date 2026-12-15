import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_classifier(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float = 0.5,
) -> dict:
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities, dtype=float)

    if len(y_true) == 0 or len(y_true) != len(probabilities):
        raise ValueError("Invalid prediction lengths.")

    if set(np.unique(y_true)) != {0, 1}:
        raise ValueError("Both target classes must be present.")

    if not np.isfinite(probabilities).all():
        raise ValueError("Non-finite probabilities detected.")

    if not ((probabilities >= 0) & (probabilities <= 1)).all():
        raise ValueError("Probabilities must be between 0 and 1.")

    if not 0 <= threshold <= 1:
        raise ValueError("Invalid classification threshold.")

    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "f2": float(
            fbeta_score(
                y_true,
                predictions,
                beta=2,
                zero_division=0,
            )
        ),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "average_precision": float(average_precision_score(y_true, probabilities)),
        "flag_rate": float(predictions.mean()),
        "confusion_matrix": {
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_positives": int(tp),
        },
    }


def select_threshold(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    minimum_precision: float = 0.35,
) -> dict:
    if not 0 <= minimum_precision <= 1:
        raise ValueError("Invalid minimum precision.")

    candidates = []

    for threshold in np.linspace(0.05, 0.95, 91):
        metrics = evaluate_classifier(
            y_true,
            probabilities,
            float(threshold),
        )

        if metrics["precision"] >= minimum_precision and metrics["recall"] > 0:
            candidates.append(metrics)

    if not candidates:
        raise ValueError("No threshold satisfies the minimum precision.")

    return max(
        candidates,
        key=lambda metrics: (
            metrics["f2"],
            metrics["precision"],
            metrics["threshold"],
        ),
    )
