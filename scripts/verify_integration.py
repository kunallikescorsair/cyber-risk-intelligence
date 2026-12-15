from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import text

from src.pipelines.database import get_engine

PROJECT_ROOT = Path(__file__).resolve().parents[1]

EXPECTED_PATH = PROJECT_ROOT / "reports" / "final_evaluation" / "test_predictions.csv"


def main() -> None:
    expected = pd.read_csv(EXPECTED_PATH)

    engine = get_engine()

    try:
        with engine.connect() as connection:
            actual = pd.read_sql_query(
                text("""
                    SELECT DISTINCT ON (p.finding_id)
                        p.finding_id,
                        f.engagement_id,
                        p.run_id,
                        p.predicted_rank,
                        p.rule_based_score,
                        p.review_probability,
                        p.review_flag
                    FROM model_predictions AS p
                    JOIN findings AS f
                        ON p.finding_id = f.finding_id
                    ORDER BY
                        p.finding_id,
                        p.predicted_at DESC,
                        p.prediction_id DESC
                """),
                connection,
            )

    finally:
        engine.dispose()

    actual = actual[actual["finding_id"].isin(expected["finding_id"])]

    compared = expected.merge(
        actual,
        on=["finding_id", "engagement_id"],
        suffixes=("_offline", "_database"),
        validate="one_to_one",
    )

    print("END-TO-END INTEGRATION VERIFICATION")
    print("=" * 55)

    if len(compared) != len(expected):
        raise ValueError("Database prediction coverage is incomplete.")

    if not (compared.groupby("engagement_id")["run_id"].nunique().eq(1).all()):
        raise ValueError("Inconsistent prediction runs within engagements.")

    np.testing.assert_array_equal(
        compared["predicted_rank_offline"],
        compared["predicted_rank_database"],
    )

    print("PASS: Risk rankings match.")

    # PostgreSQL stores rule scores to three decimal places.
    np.testing.assert_allclose(
        compared["rule_based_score_offline"],
        compared["rule_based_score_database"],
        rtol=0,
        atol=0.000501,
    )

    print("PASS: Rule-based scores match.")

    np.testing.assert_allclose(
        compared["review_probability_offline"],
        compared["review_probability_database"],
        rtol=0,
        atol=1e-6,
    )

    print("PASS: Review scores match.")

    np.testing.assert_array_equal(
        compared["review_flag_offline"].astype(int),
        compared["review_flag_database"].astype(int),
    )

    print("PASS: Review flags match.")

    print(f"\nFindings verified: {len(compared):,}")
    print(f"Engagements verified: {compared['engagement_id'].nunique()}")

    print("\nIntegration verification completed successfully.")


if __name__ == "__main__":
    main()
