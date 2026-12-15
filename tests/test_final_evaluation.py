from src.evaluation.evaluate_models import (
    classifier_accepted,
    ranking_accepted,
)


def test_ranking_acceptance():
    baseline = {
        "ndcg_at_10": 0.78,
        "precision_at_10": 0.85,
    }

    candidate = {
        "ndcg_at_10": 0.86,
        "precision_at_10": 0.90,
    }

    assert ranking_accepted(baseline, candidate)


def test_ranking_rejection():
    baseline = {
        "ndcg_at_10": 0.78,
        "precision_at_10": 0.85,
    }

    candidate = {
        "ndcg_at_10": 0.90,
        "precision_at_10": 0.80,
    }

    assert not ranking_accepted(baseline, candidate)


def test_classifier_acceptance():
    metrics = {
        "average_precision": 0.49,
        "precision": 0.36,
        "recall": 0.74,
    }

    assert classifier_accepted(
        metrics,
        baseline_ap=0.19,
    )


def test_classifier_rejection():
    metrics = {
        "average_precision": 0.49,
        "precision": 0.30,
        "recall": 0.85,
    }

    assert not classifier_accepted(
        metrics,
        baseline_ap=0.19,
    )
