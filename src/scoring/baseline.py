import json
from pathlib import Path

import pandas as pd

from src.evaluation.ranking_metrics import evaluate_ranking

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "baseline"

WEIGHTS = {
    "severity": 0.40,
    "asset_criticality": 0.35,
    "exploitability": 0.25,
}

SEVERITY_FALLBACK = {
    "Informational": 0.0,
    "Low": 2.0,
    "Medium": 5.5,
    "High": 8.0,
    "Critical": 9.5,
}


def severity_score(df: pd.DataFrame) -> pd.Series:
    cvss = pd.to_numeric(df["cvss_base_score"])

    fallback = df["initial_severity"].map(SEVERITY_FALLBACK)

    severity = cvss.fillna(fallback)

    if not severity.between(0, 10).all():
        raise ValueError("Invalid or missing severity score.")

    return severity


def calculate_rule_score(df: pd.DataFrame) -> pd.Series:
    severity = severity_score(df)

    criticality = pd.to_numeric(df["asset_criticality"])
    exploitability = pd.to_numeric(df["exploitability_score"])

    if not criticality.between(1, 5).all():
        raise ValueError("Invalid asset criticality.")

    if not exploitability.between(0, 10).all():
        raise ValueError("Invalid exploitability score.")

    score = (
        WEIGHTS["severity"] * severity
        + WEIGHTS["asset_criticality"] * criticality * 2
        + WEIGHTS["exploitability"] * exploitability
    )

    return score.rename("rule_based_score")


def rank_findings(
    df: pd.DataFrame,
    score_column: str = "rule_based_score",
) -> pd.DataFrame:
    ranked = df.sort_values(
        ["engagement_id", score_column, "finding_id"],
        ascending=[True, False, True],
    ).copy()

    ranked["predicted_rank"] = ranked.groupby("engagement_id").cumcount() + 1

    return ranked


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_DIR / "validation.csv")

    df["cvss_only_score"] = severity_score(df)
    df["rule_based_score"] = calculate_rule_score(df)

    results = {}

    for name, column in {
        "cvss_only": "cvss_only_score",
        "rule_based": "rule_based_score",
    }.items():
        metrics = evaluate_ranking(df, column)
        results[name] = metrics

        print(f"\n{name.upper()}")
        print("-" * 40)

        for metric, value in metrics.items():
            print(f"{metric:<20} {value:.4f}")

    ranked = rank_findings(df)

    ranked.to_csv(
        OUTPUT_DIR / "validation_rankings.csv",
        index=False,
    )

    with (OUTPUT_DIR / "validation_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)

    print("\nBaseline evaluation completed.")
    print(f"Findings evaluated: {len(df):,}")
    print(f"Engagements: {df['engagement_id'].nunique()}")
    print(f"Reports saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
