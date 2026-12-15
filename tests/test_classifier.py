import numpy as np
import pytest

from src.evaluation.classification_metrics import (
    evaluate_classifier,
    select_threshold,
)
from src.models.train_classifier import build_models


def test_perfect_classifier():
    labels = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.2, 0.8, 0.9])

    metrics = evaluate_classifier(labels, probabilities)

    for metric in [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "f2",
        "roc_auc",
        "average_precision",
    ]:
        assert metrics[metric] == pytest.approx(1.0)


def test_confusion_matrix():
    labels = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.8, 0.3, 0.9])

    metrics = evaluate_classifier(labels, probabilities)

    assert metrics["confusion_matrix"] == {
        "true_negatives": 1,
        "false_positives": 1,
        "false_negatives": 1,
        "true_positives": 1,
    }


def test_threshold_effect():
    labels = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.4, 0.6, 0.9])

    low = evaluate_classifier(
        labels,
        probabilities,
        threshold=0.3,
    )

    high = evaluate_classifier(
        labels,
        probabilities,
        threshold=0.8,
    )

    assert low["recall"] > high["recall"]
    assert low["flag_rate"] > high["flag_rate"]


def test_threshold_selection():
    labels = np.array([0, 0, 0, 1, 1, 1])
    probabilities = np.array(
        [
            0.1,
            0.2,
            0.3,
            0.6,
            0.7,
            0.9,
        ]
    )

    result = select_threshold(
        labels,
        probabilities,
        minimum_precision=0.35,
    )

    assert result["f2"] == pytest.approx(1.0)
    assert result["precision"] == pytest.approx(1.0)
    assert result["recall"] == pytest.approx(1.0)


def test_unachievable_precision():
    labels = np.array([1, 0, 0, 0])
    probabilities = np.array([0.1, 0.8, 0.9, 0.95])

    with pytest.raises(ValueError, match="No threshold"):
        select_threshold(
            labels,
            probabilities,
            minimum_precision=0.9,
        )


def test_invalid_probabilities():
    labels = np.array([0, 1])
    probabilities = np.array([-0.1, 1.2])

    with pytest.raises(ValueError, match="Probabilities"):
        evaluate_classifier(labels, probabilities)


def test_invalid_threshold():
    labels = np.array([0, 1])
    probabilities = np.array([0.1, 0.9])

    with pytest.raises(ValueError, match="threshold"):
        evaluate_classifier(
            labels,
            probabilities,
            threshold=1.5,
        )


def test_single_class_rejected():
    labels = np.array([0, 0])
    probabilities = np.array([0.1, 0.2])

    with pytest.raises(ValueError, match="Both target"):
        evaluate_classifier(labels, probabilities)


def test_model_construction():
    labels = np.array([0, 0, 0, 1])

    models = build_models(labels)

    assert set(models) == {
        "dummy",
        "logistic_regression",
        "random_forest",
        "xgboost",
    }

    assert models["xgboost"].get_params()["scale_pos_weight"] == pytest.approx(3.0)
