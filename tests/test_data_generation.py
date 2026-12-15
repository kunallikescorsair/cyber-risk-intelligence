import pandas as pd
import pytest

from src.data_generation.generator import generate_dataset


@pytest.fixture(scope="module")
def datasets():
    return generate_dataset(seed=42)


def test_record_counts(datasets):
    assert len(datasets["clients"]) == 25
    assert len(datasets["engagements"]) == 70
    assert len(datasets["assets"]) == 2115
    assert len(datasets["findings"]) == 20_000
    assert len(datasets["triage_decisions"]) == 20_000


def test_unique_primary_keys(datasets):
    keys = {
        "clients": "client_id",
        "engagements": "engagement_id",
        "assets": "asset_id",
        "findings": "finding_id",
        "triage_decisions": "finding_id",
    }

    for table, key in keys.items():
        assert datasets[table][key].is_unique
        assert datasets[table][key].notna().all()


def test_referential_integrity(datasets):
    clients = datasets["clients"]
    engagements = datasets["engagements"]
    assets = datasets["assets"]
    findings = datasets["findings"]
    decisions = datasets["triage_decisions"]

    assert engagements["client_id"].isin(clients["client_id"]).all()

    assert assets["engagement_id"].isin(engagements["engagement_id"]).all()

    assert findings["engagement_id"].isin(engagements["engagement_id"]).all()

    assert findings["asset_id"].isin(assets["asset_id"]).all()

    assert set(decisions["finding_id"]) == set(findings["finding_id"])

    merged = findings.merge(
        assets[["asset_id", "engagement_id"]],
        on="asset_id",
        suffixes=("_finding", "_asset"),
        validate="many_to_one",
    )

    assert (merged["engagement_id_finding"] == merged["engagement_id_asset"]).all()


def test_feature_ranges(datasets):
    findings = datasets["findings"]
    assets = datasets["assets"]

    assert findings["cvss_base_score"].dropna().between(0, 10).all()

    assert findings["exploitability_score"].between(0, 10).all()

    assert findings["evidence_quality"].between(0, 1).all()

    assert assets["asset_criticality"].between(1, 5).all()

    assert (findings["suspected_duplicate_count"] >= 0).all()
    assert (findings["affected_component_count"] >= 1).all()


def test_target_variables(datasets):
    decisions = datasets["triage_decisions"]

    assert set(decisions["final_priority"]) == {0, 1, 2, 3, 4}

    review_rate = (decisions["review_outcome"] != "Confirmed").mean()

    assert 0.10 <= review_rate <= 0.30

    excluded = decisions[~decisions["include_in_report"]]

    assert (excluded["final_priority"] == 0).all()


def test_temporal_integrity(datasets):
    merged = (
        datasets["findings"]
        .merge(
            datasets["triage_decisions"],
            on="finding_id",
            validate="one_to_one",
        )
        .merge(
            datasets["engagements"],
            on="engagement_id",
            validate="many_to_one",
        )
    )

    assert (merged["detected_at"] >= merged["started_at"]).all()

    assert (merged["snapshot_at"] >= merged["detected_at"]).all()

    assert (merged["reviewed_at"] > merged["snapshot_at"]).all()

    assert (merged["reviewed_at"] <= merged["completed_at"]).all()


def test_missing_values(datasets):
    findings = datasets["findings"]

    missing_cvss_rate = findings["cvss_base_score"].isna().mean()

    assert 0.02 <= missing_cvss_rate <= 0.08

    assert (findings["cvss_base_score"].isna() == findings["cvss_version"].isna()).all()

    assert findings["known_exploitation"].isna().any()


def test_reproducibility(datasets):
    regenerated = generate_dataset(seed=42)

    for name in datasets:
        pd.testing.assert_frame_equal(
            datasets[name],
            regenerated[name],
        )
