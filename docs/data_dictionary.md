
# Data Dictionary

## Data Provenance

All records are synthetically generated using a
reproducible random seed. No actual client security
assessment data is included.

## Database Tables

| Table | Description |
|---|---|
| clients | Synthetic client organisations |
| engagements | Security assessment engagements |
| assets | Assets associated with engagements |
| findings | Security findings and input attributes |
| triage_decisions | Synthetic historical consultant outcomes |
| model_predictions | Model inference history |

## Input Features

| Feature | Type | Description |
|---|---|---|
| cvss_base_score | Numerical | Technical severity, 0–10 |
| cvss_version | Categorical | CVSS scoring version |
| cwe_id | Categorical | Weakness classification |
| initial_severity | Categorical | Initial finding severity |
| asset_criticality | Ordinal | Business importance, 1–5 |
| asset_type | Categorical | Asset category |
| asset_environment | Categorical | Operational environment |
| internet_facing | Binary | Externally accessible asset |
| sensitive_data_present | Binary | Asset contains sensitive data |
| authentication_required | Binary | Exploitation requires authentication |
| exploitability_score | Numerical | Synthetic exploitability rating, 0–10 |
| compensating_controls | Binary | Additional mitigating controls |
| evidence_quality | Numerical | Evidence quality, 0–1 |
| detection_source | Categorical | Scanner, manual or hybrid detection |
| suspected_duplicate_count | Integer | Number of suspected duplicates |
| affected_component_count | Integer | Number of affected components |
| known_exploitation | Binary/nullable | Known exploitation status |
| finding_age_days | Integer | Days between detection and feature snapshot |

## Ranking Target

`final_priority` represents the synthetic historical
consultant's final priority decision.

| Value | Meaning |
|---|---|
| 0 | Informational or non-actionable |
| 1 | Low |
| 2 | Medium |
| 3 | High |
| 4 | Critical |

## Classification Target

`review_required` identifies findings whose historical
review outcome differed from Confirmed.

| Value | Meaning |
|---|---|
| 0 | Confirmed |
| 1 | Requires additional review |

Possible review outcomes:

- Confirmed
- False Positive
- Duplicate
- Incorrect Severity
- Mislabelled
- Low Value

## Prediction Outputs

| Field | Description |
|---|---|
| run_id | Unique prediction run identifier |
| model_version | Model configuration version |
| rule_based_score | Deterministic risk score, 0–10 |
| ml_ranking_score | Learned ranking decision score |
| ranking_method | Baseline or hybrid |
| predicted_rank | Position within engagement |
| review_probability | Uncalibrated classifier score |
| review_flag | Additional review recommendation |
| predicted_at | Prediction creation timestamp |

## Missing Values

The dataset deliberately includes missing CVSS scores,
CVSS versions and known exploitation status.

The rule-based model uses initial severity as a fallback
when a CVSS score is unavailable.

Machine learning preprocessing uses numerical median
imputation, missingness indicators and categorical
missing-value encoding.

## Leakage Prevention

The following fields are excluded from model inputs:

- Finding, asset, engagement and client identifiers.
- Consultant identifiers and review notes.
- Final severity and final priority.
- Review outcomes and report inclusion decisions.
- Post-review timestamps.
- Review-required target labels.

Finding age is calculated relative to the feature
snapshot date, not the later consultant review date.
