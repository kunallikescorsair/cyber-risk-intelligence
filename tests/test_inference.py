from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.pipelines import batch_inference
from src.pipelines.batch_inference import score_findings


@pytest.fixture
def sample_findings():
    return pd.DataFrame(
        {
            "finding_id": ["F-001", "F-002", "F-003"],
            "engagement_id": ["ENG-001"] * 3,
            "cvss_base_score": [9.0, 7.0, 4.0],
            "initial_severity": ["Critical", "High", "Medium"],
            "asset_criticality": [5, 3, 2],
            "exploitability_score": [9.0, 6.0, 3.0],
        }
    )


def test_manual_fallback(sample_findings):
    result = score_findings(
        sample_findings,
        ranker={},
        classifier={},
        ranking_enabled=False,
        review_enabled=False,
    )

    assert result["ranking_method"].eq("baseline").all()

    assert result["review_flag"].all()

    assert result["review_probability"].isna().all()

    assert result["predicted_rank"].tolist() == [1, 2, 3]


def test_empty_findings_rejected(sample_findings):
    with pytest.raises(ValueError, match="No findings"):
        score_findings(
            sample_findings.iloc[:0],
            {},
            {},
            False,
            False,
        )


def test_duplicate_findings_rejected(sample_findings):
    duplicated = pd.concat(
        [
            sample_findings,
            sample_findings,
        ]
    )

    with pytest.raises(ValueError, match="Duplicate"):
        score_findings(
            duplicated,
            {},
            {},
            False,
            False,
        )


def test_approved_models(
    sample_findings,
    monkeypatch,
):
    monkeypatch.setattr(
        batch_inference,
        "prepare_features",
        lambda df: df,
    )

    preprocessor = SimpleNamespace(
        transform=lambda df: df,
    )

    ranker = {
        "preprocessor": preprocessor,
        "model": SimpleNamespace(
            decision_function=lambda x: np.array(
                [
                    1.0,
                    3.0,
                    0.0,
                ]
            )
        ),
        "alpha": 0.75,
    }

    classifier = {
        "preprocessor": preprocessor,
        "model": SimpleNamespace(
            predict_proba=lambda x: np.array(
                [
                    [0.9, 0.1],
                    [0.2, 0.8],
                    [0.7, 0.3],
                ]
            )
        ),
        "threshold": 0.45,
    }

    result = score_findings(
        sample_findings,
        ranker,
        classifier,
        True,
        True,
    )

    assert result["ranking_method"].eq("hybrid").all()

    assert result.iloc[0]["finding_id"] == "F-002"

    assert result["review_flag"].sum() == 1

    assert result.loc[
        result["finding_id"] == "F-002",
        "review_flag",
    ].iloc[0]


def test_labels_not_required(sample_findings):
    assert "final_priority" not in sample_findings
    assert "review_required" not in sample_findings

    result = score_findings(
        sample_findings,
        {},
        {},
        False,
        False,
    )

    assert len(result) == len(sample_findings)
