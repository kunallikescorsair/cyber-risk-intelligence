import pandas as pd
import pytest

from src.pipelines.prepare_dataset import (
    FEATURE_COLUMNS,
    TARGET_COLUMNS,
    chronological_split,
)


@pytest.fixture
def sample_dataset():
    rows = []

    for i in range(70):
        started = pd.Timestamp("2023-12-01") + pd.Timedelta(days=i * 15)

        for j in range(2):
            rows.append(
                {
                    "finding_id": f"F-{i}-{j}",
                    "engagement_id": f"ENG-{i:03d}",
                    "started_at": started,
                    "reviewed_at": started + pd.Timedelta(days=12),
                }
            )

    return pd.DataFrame(rows)


def test_feature_target_separation():
    assert len(FEATURE_COLUMNS) == 18
    assert len(TARGET_COLUMNS) == 2
    assert len(set(FEATURE_COLUMNS)) == 18

    assert not set(FEATURE_COLUMNS).intersection(TARGET_COLUMNS)

    forbidden = {
        "finding_id",
        "engagement_id",
        "client_id",
        "reviewed_at",
        "final_severity",
        "review_outcome",
        "include_in_report",
    }

    assert not forbidden.intersection(FEATURE_COLUMNS)


def test_split_counts(sample_dataset):
    splits = chronological_split(sample_dataset)

    assert splits["train"]["engagement_id"].nunique() == 49
    assert splits["validation"]["engagement_id"].nunique() == 10
    assert splits["test"]["engagement_id"].nunique() == 11

    assert sum(len(split) for split in splits.values()) == len(sample_dataset)


def test_no_engagement_overlap(sample_dataset):
    splits = chronological_split(sample_dataset)

    train = set(splits["train"]["engagement_id"])
    validation = set(splits["validation"]["engagement_id"])
    test = set(splits["test"]["engagement_id"])

    assert train.isdisjoint(validation)
    assert train.isdisjoint(test)
    assert validation.isdisjoint(test)


def test_chronological_order(sample_dataset):
    splits = chronological_split(sample_dataset)

    assert (
        splits["train"]["reviewed_at"].max() < splits["validation"]["started_at"].min()
    )

    assert (
        splits["validation"]["reviewed_at"].max() < splits["test"]["started_at"].min()
    )


def test_temporal_leakage_rejected(sample_dataset):
    sample_dataset.loc[0, "reviewed_at"] = pd.Timestamp("2030-01-01")

    with pytest.raises(ValueError, match="Temporal leakage"):
        chronological_split(sample_dataset)
