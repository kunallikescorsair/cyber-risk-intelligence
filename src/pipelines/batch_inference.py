import argparse
import json
from pathlib import Path
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
from sqlalchemy import text

from src.features.preprocessing import prepare_features
from src.models.train_ranker import calculate_hybrid_score
from src.pipelines.database import get_engine
from src.scoring.baseline import (
    calculate_rule_score,
    rank_findings,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "models"
EVALUATION_PATH = PROJECT_ROOT / "reports" / "final_evaluation" / "test_metrics.json"


def load_approved_models():
    report = json.loads(EVALUATION_PATH.read_text(encoding="utf-8"))

    ranker = joblib.load(MODEL_DIR / "ranking_model.joblib")

    classifier = joblib.load(MODEL_DIR / "review_classifier.joblib")

    ranking_report = report["ranking"]
    classification_report = report["classification"]

    # Check that the artifacts match the evaluated configuration.

    if (
        ranker["selected_model"] != ranking_report["selected_candidate"]
        or ranker["alpha"] != ranking_report["alpha"]
    ):
        raise ValueError("Ranker does not match the evaluation report.")

    if (
        classifier["selected_model"] != classification_report["selected_model"]
        or classifier["threshold"] != classification_report["threshold"]
    ):
        raise ValueError("Classifier does not match the evaluation report.")

    ranking_enabled = (
        ranking_report["candidate_accepted"] is True
        and ranking_report["approved_method"] != "rule_based"
    )

    review_enabled = (
        classification_report["candidate_accepted"] is True
        and classification_report["approved_method"] != "manual_review"
    )

    return (
        ranker,
        classifier,
        ranking_enabled,
        review_enabled,
    )


def score_findings(
    df: pd.DataFrame,
    ranker: dict,
    classifier: dict,
    ranking_enabled: bool,
    review_enabled: bool,
) -> pd.DataFrame:
    if df.empty:
        raise ValueError("No findings available for inference.")

    if not df["finding_id"].is_unique:
        raise ValueError("Duplicate finding IDs.")

    scored = df.copy()

    scored["rule_based_score"] = calculate_rule_score(scored)

    # Risk ranking.

    if ranking_enabled:
        features = ranker["preprocessor"].transform(prepare_features(scored))

        scored["ml_ranking_score"] = ranker["model"].decision_function(features)

        scored["operational_score"] = calculate_hybrid_score(
            scored,
            ranker["alpha"],
        )

        scored["ranking_method"] = "hybrid"

    else:
        scored["ml_ranking_score"] = np.nan

        scored["operational_score"] = scored["rule_based_score"]

        scored["ranking_method"] = "baseline"

    # Independent human-review classification.

    if review_enabled:
        features = classifier["preprocessor"].transform(prepare_features(scored))

        probabilities = classifier["model"].predict_proba(features)[:, 1]

        if not np.isfinite(probabilities).all():
            raise ValueError("Invalid classifier predictions.")

        if not ((probabilities >= 0) & (probabilities <= 1)).all():
            raise ValueError("Classifier scores outside valid range.")

        scored["review_probability"] = probabilities

        scored["review_flag"] = probabilities >= classifier["threshold"]

    else:
        # Fallback: every finding remains subject to manual review.
        scored["review_probability"] = np.nan
        scored["review_flag"] = True

    return rank_findings(
        scored,
        score_column="operational_score",
    )


def persist_predictions(
    connection,
    scored: pd.DataFrame,
    run_id,
    model_version: str,
) -> None:
    records = []

    for row in scored.itertuples(index=False):
        records.append(
            {
                "finding_id": row.finding_id,
                "run_id": str(run_id),
                "model_version": model_version,
                "rule_based_score": float(row.rule_based_score),
                "ml_ranking_score": (
                    float(row.ml_ranking_score)
                    if pd.notna(row.ml_ranking_score)
                    else None
                ),
                "ranking_method": row.ranking_method,
                "predicted_rank": int(row.predicted_rank),
                "review_probability": (
                    float(row.review_probability)
                    if pd.notna(row.review_probability)
                    else None
                ),
                "review_flag": bool(row.review_flag),
            }
        )

    connection.execute(
        text("""
            INSERT INTO model_predictions (
                finding_id,
                run_id,
                model_version,
                rule_based_score,
                ml_ranking_score,
                ranking_method,
                predicted_rank,
                review_probability,
                review_flag
            )
            VALUES (
                :finding_id,
                CAST(:run_id AS UUID),
                :model_version,
                :rule_based_score,
                :ml_ranking_score,
                :ranking_method,
                :predicted_rank,
                :review_probability,
                :review_flag
            )
        """),
        records,
    )


def run_inference(engagement_id: str) -> None:
    (
        ranker,
        classifier,
        ranking_enabled,
        review_enabled,
    ) = load_approved_models()

    query = (PROJECT_ROOT / "sql" / "reporting.sql").read_text(encoding="utf-8")

    run_id = uuid4()

    ranker_version = ranker["model_version"] if ranking_enabled else "baseline"

    classifier_version = (
        classifier["model_version"] if review_enabled else "manual-review"
    )

    model_version = f"{ranker_version}+{classifier_version}"

    engine = get_engine()

    try:
        with engine.begin() as connection:
            findings = pd.read_sql_query(
                text(query),
                connection,
                params={
                    "engagement_id": engagement_id,
                },
            )

            scored = score_findings(
                findings,
                ranker,
                classifier,
                ranking_enabled,
                review_enabled,
            )

            persist_predictions(
                connection,
                scored,
                run_id,
                model_version,
            )

    finally:
        engine.dispose()

    print("Batch inference completed successfully.")
    print(f"Engagement: {engagement_id}")
    print(f"Run ID: {run_id}")
    print(f"Findings scored: {len(scored):,}")
    print(f"Model version: {model_version}")
    print(f"Review flags: {scored['review_flag'].sum():,}")
    print(f"Flag rate: {scored['review_flag'].mean():.2%}")

    print("\nTop 10 ranked findings:")

    print(
        scored[
            [
                "predicted_rank",
                "finding_id",
                "title",
                "rule_based_score",
                "review_probability",
                "review_flag",
            ]
        ]
        .head(10)
        .to_string(index=False)
    )


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--engagement-id",
        required=True,
    )

    args = parser.parse_args()

    run_inference(args.engagement_id)


if __name__ == "__main__":
    main()
