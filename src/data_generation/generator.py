from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_CLIENTS = 25
N_ENGAGEMENTS = 70
N_FINDINGS = 20_000

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "data" / "synthetic"

INDUSTRIES = [
    "Finance",
    "Healthcare",
    "Technology",
    "Retail",
    "Government",
    "Education",
    "Manufacturing",
    "Telecommunications",
]

ASSET_TYPES = [
    "Web Application",
    "API",
    "Database",
    "Server",
    "Cloud Service",
    "Network Device",
    "Authentication Service",
]

ENVIRONMENTS = ["Production", "Development", "Testing", "Staging"]

ENGAGEMENT_TYPES = [
    "Web Application Assessment",
    "Infrastructure Assessment",
    "Cloud Security Assessment",
    "Network Penetration Test",
    "API Security Assessment",
]

# Finding title, CWE category, typical simulated severity.
VULNERABILITIES = [
    ("SQL Injection", "CWE-89", 8.8),
    ("Cross-Site Scripting", "CWE-79", 6.1),
    ("Improper Access Control", "CWE-284", 8.0),
    ("Weak Authentication", "CWE-287", 7.5),
    ("Outdated Software", "CWE-1104", 7.0),
    ("Security Misconfiguration", "CWE-16", 5.5),
    ("Hard-coded Credentials", "CWE-798", 8.5),
    ("Sensitive Data Exposure", "CWE-200", 6.5),
    ("Missing Security Headers", "CWE-693", 3.5),
    ("Information Disclosure", "CWE-200", 3.2),
    ("Insecure Communication", "CWE-319", 6.4),
    ("Missing Authentication", "CWE-306", 8.7),
]

SEVERITIES = [
    "Informational",
    "Low",
    "Medium",
    "High",
    "Critical",
]


def severity_from_score(score: float) -> str:
    index = np.searchsorted(
        [0.1, 4.0, 7.0, 9.0],
        score,
        side="right",
    )
    return SEVERITIES[int(index)]


def generate_dataset(seed: int = SEED) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)

    clients = []
    engagements = []
    assets = []
    findings = []
    triage_decisions = []

    # 1. Generate synthetic clients.

    for i in range(N_CLIENTS):
        clients.append(
            {
                "client_id": f"CL-{i + 1:03d}",
                "client_name": f"Synthetic Organisation {i + 1:03d}",
                "industry": str(rng.choice(INDUSTRIES)),
                "organisation_size": str(
                    rng.choice(
                        ["Small", "Medium", "Large"],
                        p=[0.25, 0.45, 0.30],
                    )
                ),
            }
        )

    client_ids = [client["client_id"] for client in clients]

    assigned_clients = (
        client_ids
        + rng.choice(
            client_ids,
            size=N_ENGAGEMENTS - N_CLIENTS,
        ).tolist()
    )

    rng.shuffle(assigned_clients)

    # Allocate exactly 20,000 findings across engagements.

    finding_counts = 100 + rng.multinomial(
        N_FINDINGS - N_ENGAGEMENTS * 100,
        rng.dirichlet(np.full(N_ENGAGEMENTS, 8.0)),
    )

    finding_counter = 0
    asset_counter = 0

    # 2. Generate chronological engagements.

    for i in range(N_ENGAGEMENTS):
        engagement_id = f"ENG-{i + 1:03d}"

        started_at = date(2023, 12, 1) + timedelta(days=15 * i)
        completed_at = started_at + timedelta(days=13)
        snapshot_at = started_at + timedelta(days=9)

        engagements.append(
            {
                "engagement_id": engagement_id,
                "client_id": assigned_clients[i],
                "engagement_type": str(rng.choice(ENGAGEMENT_TYPES)),
                "started_at": started_at,
                "completed_at": completed_at,
            }
        )

        # Simulate differences between engagements.

        consultant_bias = rng.normal(0, 0.30)
        engagement_assets = []

        # 3. Generate assets.

        n_assets = int(rng.integers(20, 41))

        for _ in range(n_assets):
            asset_counter += 1

            environment = str(
                rng.choice(
                    ENVIRONMENTS,
                    p=[0.55, 0.15, 0.15, 0.15],
                )
            )

            if environment == "Production":
                criticality = int(
                    rng.choice(
                        [1, 2, 3, 4, 5],
                        p=[0.03, 0.07, 0.20, 0.40, 0.30],
                    )
                )
            else:
                criticality = int(
                    rng.choice(
                        [1, 2, 3, 4, 5],
                        p=[0.30, 0.35, 0.25, 0.08, 0.02],
                    )
                )

            asset = {
                "asset_id": f"AST-{asset_counter:05d}",
                "engagement_id": engagement_id,
                "asset_name": f"Synthetic Asset {asset_counter:05d}",
                "asset_type": str(rng.choice(ASSET_TYPES)),
                "asset_environment": environment,
                "asset_criticality": criticality,
                "internet_facing": bool(
                    rng.random() < (0.50 if environment == "Production" else 0.20)
                ),
                "sensitive_data_present": bool(
                    rng.random() < 0.12 + 0.13 * criticality
                ),
            }

            assets.append(asset)
            engagement_assets.append(asset)

        # 4. Generate security findings.

        for _ in range(int(finding_counts[i])):
            finding_counter += 1
            finding_id = f"F-{finding_counter:05d}"

            asset = engagement_assets[int(rng.integers(0, len(engagement_assets)))]

            title, cwe_id, typical_severity = VULNERABILITIES[
                int(rng.integers(0, len(VULNERABILITIES)))
            ]

            true_score = round(
                float(
                    np.clip(
                        rng.normal(typical_severity, 1.1),
                        0,
                        10,
                    )
                ),
                1,
            )

            true_severity = severity_from_score(true_score)
            initial_severity = true_severity

            detection_source = str(
                rng.choice(
                    ["Automated Scanner", "Manual Assessment", "Hybrid"],
                    p=[0.55, 0.30, 0.15],
                )
            )

            if detection_source == "Automated Scanner":
                evidence_quality = float(rng.beta(5, 2.5))
            else:
                evidence_quality = float(rng.beta(9, 2))

            # Occasionally simulate incorrect severity assignments.

            if rng.random() < 0.06 + 0.20 * (1 - evidence_quality):
                original_index = SEVERITIES.index(true_severity)

                shifted_index = int(
                    np.clip(
                        original_index + rng.choice([-1, 1]),
                        0,
                        4,
                    )
                )

                initial_severity = SEVERITIES[shifted_index]

            severity_mismatch = initial_severity != true_severity

            exploitability = round(
                float(
                    np.clip(
                        0.70 * true_score + rng.normal(1, 1.6),
                        0,
                        10,
                    )
                ),
                2,
            )

            authentication_required = bool(rng.random() < 0.45)
            compensating_controls = bool(rng.random() < 0.35)

            duplicate_count = int(
                rng.poisson(0.65 if detection_source == "Automated Scanner" else 0.15)
            )

            component_count = int(min(1 + rng.geometric(0.50) - 1, 15))

            known_exploitation = (
                None
                if rng.random() < 0.10
                else bool(rng.random() < exploitability / 35)
            )

            missing_cvss = rng.random() < 0.05

            detected_at = started_at + timedelta(days=int(rng.integers(0, 10)))

            findings.append(
                {
                    "finding_id": finding_id,
                    "engagement_id": engagement_id,
                    "asset_id": asset["asset_id"],
                    "title": title,
                    "description": (
                        f"Synthetic {title} finding on {asset['asset_name']}."
                    ),
                    "cve_id": None,
                    "cwe_id": cwe_id,
                    "cvss_version": None if missing_cvss else "3.1",
                    "cvss_base_score": None if missing_cvss else true_score,
                    "initial_severity": initial_severity,
                    "authentication_required": authentication_required,
                    "exploitability_score": exploitability,
                    "compensating_controls": compensating_controls,
                    "evidence_quality": round(evidence_quality, 3),
                    "detection_source": detection_source,
                    "suspected_duplicate_count": duplicate_count,
                    "affected_component_count": component_count,
                    "known_exploitation": known_exploitation,
                    "detected_at": detected_at,
                    "snapshot_at": snapshot_at,
                }
            )

            # 5. Simulate consultant risk-prioritisation decisions.

            criticality_score = asset["asset_criticality"] * 2

            latent_risk = (
                0.30 * true_score
                + 0.38 * criticality_score
                + 0.22 * exploitability
                + 0.75 * asset["internet_facing"]
                + 0.55 * asset["sensitive_data_present"]
                + 0.75 * bool(known_exploitation)
                - 0.80 * compensating_controls
                - 0.35 * authentication_required
                + consultant_bias
                + rng.normal(0, 0.65)
            )

            # Simulate an interaction between exposure
            # and business-critical assets.

            if asset["internet_facing"] and asset["asset_criticality"] >= 4:
                latent_risk += 0.65

            latent_risk = float(np.clip(latent_risk, 0, 10))

            final_priority = int(
                np.searchsorted(
                    [2.5, 4.5, 6.5, 8.2],
                    latent_risk,
                    side="right",
                )
            )

            # 6. Simulate findings requiring additional review.

            review_logit = (
                -3.6
                + 3.2 * (1 - evidence_quality)
                + 0.85 * min(duplicate_count, 4)
                + 0.65 * (detection_source == "Automated Scanner")
                + 1.60 * severity_mismatch
                + rng.normal(0, 0.35)
            )

            review_probability = 1 / (1 + np.exp(-review_logit))

            review_outcome = "Confirmed"
            final_severity = initial_severity

            if rng.random() < review_probability:
                if severity_mismatch and rng.random() < 0.70:
                    review_outcome = "Incorrect Severity"
                    final_severity = true_severity

                elif duplicate_count > 0 and rng.random() < 0.55:
                    review_outcome = "Duplicate"

                else:
                    review_outcome = str(
                        rng.choice(
                            ["False Positive", "Mislabelled", "Low Value"],
                            p=[0.40, 0.30, 0.30],
                        )
                    )

            include_in_report = review_outcome not in [
                "False Positive",
                "Duplicate",
                "Low Value",
            ]

            if not include_in_report:
                final_priority = 0

            if review_outcome == "False Positive":
                final_severity = "Informational"

            reviewed_at = snapshot_at + timedelta(days=int(rng.integers(1, 4)))

            triage_decisions.append(
                {
                    "finding_id": finding_id,
                    "final_priority": final_priority,
                    "final_severity": final_severity,
                    "review_outcome": review_outcome,
                    "include_in_report": include_in_report,
                    "consultant_id": f"CONS-{int(rng.integers(1, 6)):02d}",
                    "review_notes": f"Synthetic decision: {review_outcome}.",
                    "reviewed_at": reviewed_at,
                }
            )

    return {
        "clients": pd.DataFrame(clients),
        "engagements": pd.DataFrame(engagements),
        "assets": pd.DataFrame(assets),
        "findings": pd.DataFrame(findings),
        "triage_decisions": pd.DataFrame(triage_decisions),
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    datasets = generate_dataset()

    # Basic validation.

    assert len(datasets["clients"]) == N_CLIENTS
    assert len(datasets["engagements"]) == N_ENGAGEMENTS
    assert len(datasets["findings"]) == N_FINDINGS
    assert len(datasets["triage_decisions"]) == N_FINDINGS
    assert datasets["findings"]["finding_id"].is_unique

    print("Synthetic dataset generated successfully.\n")

    for name, dataframe in datasets.items():
        output_path = OUTPUT_DIR / f"{name}.csv"
        dataframe.to_csv(output_path, index=False)

        print(f"{name:<20} {len(dataframe):>7,} records")

    decisions = datasets["triage_decisions"]

    print("\nFinal priority distribution:")
    print(decisions["final_priority"].value_counts().sort_index().to_string())

    print("\nReview outcome distribution:")
    print(decisions["review_outcome"].value_counts().to_string())

    review_rate = (decisions["review_outcome"] != "Confirmed").mean()

    print(f"\nAdditional review rate: {review_rate:.2%}")
    print(f"\nOutput directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
