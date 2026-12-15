import numpy as np
import pandas as pd
import pytest

from src.evaluation.ranking_metrics import (
    evaluate_ranking,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from src.scoring.baseline import (
    calculate_rule_score,
    rank_findings,
)


def test_rule_score():
    df = pd.DataFrame(
        {
            "cvss_base_score": [8.5],
            "initial_severity": ["High"],
            "asset_criticality": [5],
            "exploitability_score": [7.2],
        }
    )

    scores = calculate_rule_score(df)

    assert scores.iloc[0] == pytest.approx(8.7)


def test_missing_cvss_fallback():
    df = pd.DataFrame(
        {
            "cvss_base_score": [np.nan],
            "initial_severity": ["High"],
            "asset_criticality": [3],
            "exploitability_score": [6.0],
        }
    )

    scores = calculate_rule_score(df)

    assert scores.iloc[0] == pytest.approx(6.8)


def test_score_range():
    df = pd.DataFrame(
        {
            "cvss_base_score": [0.0, 10.0],
            "initial_severity": ["Informational", "Critical"],
            "asset_criticality": [1, 5],
            "exploitability_score": [0.0, 10.0],
        }
    )

    scores = calculate_rule_score(df)

    assert scores.between(0, 10).all()
    assert scores.iloc[1] == pytest.approx(10.0)


def test_invalid_criticality_rejected():
    df = pd.DataFrame(
        {
            "cvss_base_score": [8.0],
            "initial_severity": ["High"],
            "asset_criticality": [6],
            "exploitability_score": [7.0],
        }
    )

    with pytest.raises(ValueError, match="Invalid asset"):
        calculate_rule_score(df)


def test_engagement_ranking():
    df = pd.DataFrame(
        {
            "finding_id": ["F-002", "F-001", "F-003", "F-004"],
            "engagement_id": ["E-001", "E-001", "E-001", "E-002"],
            "rule_based_score": [9.0, 9.0, 7.0, 5.0],
        }
    )

    ranked = rank_findings(df)

    assert ranked["finding_id"].tolist() == ["F-001", "F-002", "F-003", "F-004"]

    assert ranked["predicted_rank"].tolist() == [1, 2, 3, 1]


def test_precision_at_k():
    labels = np.array([4, 3, 2, 1, 0])

    assert precision_at_k(labels, 3) == pytest.approx(2 / 3)


def test_recall_at_k():
    labels = np.array([4, 2, 3, 0, 4])

    assert recall_at_k(labels, 3) == pytest.approx(2 / 3)


def test_ndcg_perfect_ranking():
    labels = np.array([4, 3, 2, 1, 0])

    assert ndcg_at_k(labels, 5) == pytest.approx(1.0)


def test_ndcg_imperfect_ranking():
    labels = np.array([0, 1, 2, 3, 4])

    assert 0 < ndcg_at_k(labels, 5) < 1


def test_no_relevant_findings():
    labels = np.array([0, 0, 0])

    assert precision_at_k(labels, 3) == 0.0
    assert recall_at_k(labels, 3) == 0.0
    assert ndcg_at_k(labels, 3) == 0.0


def test_macro_evaluation():
    df = pd.DataFrame(
        {
            "finding_id": ["F-001", "F-002", "F-003"],
            "engagement_id": ["E-001", "E-001", "E-002"],
            "rule_based_score": [9.0, 7.0, 8.0],
            "final_priority": [4, 2, 3],
        }
    )

    metrics = evaluate_ranking(
        df,
        "rule_based_score",
    )

    assert metrics["ndcg_at_10"] == pytest.approx(1.0)
    assert metrics["precision_at_5"] == pytest.approx(0.75)
