import numpy as np
import pandas as pd
import pytest

from src.models.train_ranker import (
    calculate_hybrid_score,
    create_training_pairs,
    percentile_scores,
    select_ranking_model,
)


def test_training_pairs_symmetry():
    features = np.array(
        [
            [1.0, 2.0],
            [3.0, 4.0],
            [5.0, 6.0],
        ]
    )

    metadata = pd.DataFrame(
        {
            "engagement_id": ["E1", "E1", "E1"],
            "final_priority": [1, 2, 4],
        }
    )

    x_pairs, y_pairs = create_training_pairs(
        features,
        metadata,
        pairs_per_engagement=100,
    )

    midpoint = len(y_pairs) // 2

    assert len(x_pairs) == len(y_pairs)

    np.testing.assert_array_equal(
        x_pairs[:midpoint],
        -x_pairs[midpoint:],
    )

    np.testing.assert_array_equal(
        y_pairs[:midpoint],
        1 - y_pairs[midpoint:],
    )

    assert y_pairs.mean() == pytest.approx(0.5)


def test_equal_priority_pairs_rejected():
    features = np.array([[1.0], [2.0]])

    metadata = pd.DataFrame(
        {
            "engagement_id": ["E1", "E1"],
            "final_priority": [2, 2],
        }
    )

    with pytest.raises(ValueError, match="No valid"):
        create_training_pairs(features, metadata)


def test_no_cross_engagement_pairs():
    features = np.array([[1.0], [5.0]])

    metadata = pd.DataFrame(
        {
            "engagement_id": ["E1", "E2"],
            "final_priority": [1, 4],
        }
    )

    with pytest.raises(ValueError, match="No valid"):
        create_training_pairs(features, metadata)


@pytest.fixture
def scored_findings():
    return pd.DataFrame(
        {
            "engagement_id": ["E1", "E1", "E2", "E2"],
            "rule_based_score": [8.0, 6.0, 4.0, 2.0],
            "ml_ranking_score": [-2.0, 3.0, 0.5, 2.0],
        }
    )


def test_percentile_scores(scored_findings):
    scores = percentile_scores(
        scored_findings,
        "rule_based_score",
    )

    assert scores.tolist() == [10.0, 5.0, 10.0, 5.0]


def test_hybrid_score_boundaries(scored_findings):
    baseline = calculate_hybrid_score(
        scored_findings,
        alpha=0.0,
    )

    ml = calculate_hybrid_score(
        scored_findings,
        alpha=1.0,
    )

    hybrid = calculate_hybrid_score(
        scored_findings,
        alpha=0.5,
    )

    assert baseline.tolist() == [10.0, 5.0, 10.0, 5.0]
    assert ml.tolist() == [5.0, 10.0, 5.0, 10.0]
    assert hybrid.tolist() == [7.5, 7.5, 7.5, 7.5]


def test_invalid_alpha(scored_findings):
    with pytest.raises(ValueError, match="Alpha"):
        calculate_hybrid_score(
            scored_findings,
            alpha=1.5,
        )


def test_model_selection():
    results = {
        "rule_based": {
            "ndcg_at_10": 0.78,
            "precision_at_10": 0.85,
        },
        "hybrid_25": {
            "ndcg_at_10": 0.80,
            "precision_at_10": 0.85,
        },
        "hybrid_50": {
            "ndcg_at_10": 0.84,
            "precision_at_10": 0.87,
        },
        "hybrid_75": {
            "ndcg_at_10": 0.86,
            "precision_at_10": 0.80,
        },
    }

    assert select_ranking_model(results) == "hybrid_50"


def test_fallback_to_baseline():
    results = {
        "rule_based": {
            "ndcg_at_10": 0.78,
            "precision_at_10": 0.85,
        },
        "hybrid_25": {
            "ndcg_at_10": 0.75,
            "precision_at_10": 0.86,
        },
        "hybrid_50": {
            "ndcg_at_10": 0.76,
            "precision_at_10": 0.85,
        },
        "hybrid_75": {
            "ndcg_at_10": 0.79,
            "precision_at_10": 0.82,
        },
    }

    assert select_ranking_model(results) == "rule_based"
