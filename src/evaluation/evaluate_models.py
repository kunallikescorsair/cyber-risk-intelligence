import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.evaluation.classification_metrics import evaluate_classifier
from src.evaluation.ranking_metrics import evaluate_ranking
from src.features.preprocessing import prepare_features
from src.models.train_ranker import calculate_hybrid_score
from src.scoring.baseline import (
    calculate_rule_score,
    rank_findings,
    severity_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "final_evaluation"

MINIMUM_PRECISION = 0.35


def ranking_accepted(
    baseline: dict,
    candidate: dict,
) -> bool:
    return (
        candidate["ndcg_at_10"] > baseline["ndcg_at_10"] + 1e-9
        and candidate["precision_at_10"] >= baseline["precision_at_10"] - 1e-9
    )


def classifier_accepted(
    metrics: dict,
    baseline_ap: float,
) -> bool:
    return (
        metrics["average_precision"] > baseline_ap
        and metrics["precision"] >= MINIMUM_PRECISION
        and metrics["recall"] > 0
    )


def evaluate_ranker(
    test: pd.DataFrame,
    artifact: dict,
) -> tuple[dict, pd.DataFrame]:
    scored = test.copy()

    features = artifact["preprocessor"].transform(prepare_features(scored))

    scored["cvss_only_score"] = severity_score(scored)

    scored["rule_based_score"] = calculate_rule_score(scored)

    scored["ml_ranking_score"] = artifact["model"].decision_function(features)

    scored["hybrid_score"] = calculate_hybrid_score(
        scored,
        artifact["alpha"],
    )

    metrics = {}

    for name, column in {
        "cvss_only": "cvss_only_score",
        "rule_based": "rule_based_score",
        "pairwise_ml": "ml_ranking_score",
        "selected_candidate": "hybrid_score",
    }.items():
        metrics[name] = evaluate_ranking(
            scored,
            column,
        )

    baseline = metrics["rule_based"]
    candidate = metrics["selected_candidate"]

    accepted = ranking_accepted(
        baseline,
        candidate,
    )

    approved_method = artifact["selected_model"] if accepted else "rule_based"

    score_column = "hybrid_score" if accepted else "rule_based_score"

    improvement = (
        (candidate["ndcg_at_10"] - baseline["ndcg_at_10"])
        / baseline["ndcg_at_10"]
        * 100
    )

    scored["operational_score"] = scored[score_column]

    ranked = rank_findings(
        scored,
        score_column="operational_score",
    )

    report = {
        "selected_candidate": artifact["selected_model"],
        "alpha": artifact["alpha"],
        "candidate_accepted": accepted,
        "approved_method": approved_method,
        "relative_ndcg_improvement_percent": improvement,
        "metrics": metrics,
    }

    return report, ranked


def evaluate_review_model(
    test: pd.DataFrame,
    artifact: dict,
) -> tuple[dict, pd.DataFrame]:
    features = artifact["preprocessor"].transform(prepare_features(test))

    labels = test["review_required"].to_numpy(dtype=int)

    probabilities = artifact["model"].predict_proba(features)[:, 1]

    threshold = artifact["threshold"]

    metrics = evaluate_classifier(
        labels,
        probabilities,
        threshold,
    )

    # Constant predictions using the training prevalence.
    train = pd.read_csv(
        DATA_DIR / "train.csv",
        usecols=["review_required"],
    )

    train_prevalence = float(train["review_required"].mean())

    dummy_probabilities = np.full(
        len(labels),
        train_prevalence,
    )

    dummy_metrics = evaluate_classifier(
        labels,
        dummy_probabilities,
    )

    accepted = classifier_accepted(
        metrics,
        dummy_metrics["average_precision"],
    )

    predictions = test[
        [
            "finding_id",
            "engagement_id",
            "review_required",
        ]
    ].copy()

    predictions["review_probability"] = probabilities

    predictions["review_flag"] = (probabilities >= threshold).astype(int)

    report = {
        "selected_model": artifact["selected_model"],
        "threshold": threshold,
        "minimum_precision": MINIMUM_PRECISION,
        "candidate_accepted": accepted,
        "approved_method": (
            artifact["selected_model"] if accepted else "manual_review"
        ),
        "dummy_metrics": dummy_metrics,
        "metrics": metrics,
    }

    return report, predictions


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    test = pd.read_csv(
        DATA_DIR / "test.csv",
        dtype={"cvss_version": "string"},
    )

    ranking_artifact = joblib.load(MODEL_DIR / "ranking_model.joblib")

    classifier_artifact = joblib.load(MODEL_DIR / "review_classifier.joblib")

    print("FINAL HELD-OUT MODEL EVALUATION")
    print("=" * 65)

    print(f"Test findings: {len(test):,}")
    print(f"Test engagements: {test['engagement_id'].nunique()}")
    print(f"Test review rate: {test['review_required'].mean():.2%}")

    ranking_report, rankings = evaluate_ranker(
        test,
        ranking_artifact,
    )

    classification_report, review_predictions = evaluate_review_model(
        test,
        classifier_artifact,
    )

    print("\nRANKING MODEL RESULTS")
    print("-" * 65)

    print(f"{'Model':<22}{'P@5':>10}{'P@10':>10}{'NDCG@10':>12}")

    for name, metrics in ranking_report["metrics"].items():
        print(
            f"{name:<22}"
            f"{metrics['precision_at_5']:>10.4f}"
            f"{metrics['precision_at_10']:>10.4f}"
            f"{metrics['ndcg_at_10']:>12.4f}"
        )

    print(f"\nRanking acceptance: {ranking_report['candidate_accepted']}")

    print(f"Approved ranking method: {ranking_report['approved_method']}")

    print(
        f"Relative NDCG@10 improvement: "
        f"{ranking_report['relative_ndcg_improvement_percent']:.2f}%"
    )

    print("\nREVIEW CLASSIFIER RESULTS")
    print("-" * 65)

    for name, value in classification_report["metrics"].items():
        if isinstance(value, (float, int)):
            print(f"{name:<24} {value:.4f}")

    print("\nConfusion matrix:")

    for name, value in classification_report["metrics"]["confusion_matrix"].items():
        print(f"{name:<24} {value:,}")

    print(f"\nClassifier acceptance: {classification_report['candidate_accepted']}")

    print(f"Approved review method: {classification_report['approved_method']}")

    combined = rankings.merge(
        review_predictions[
            [
                "finding_id",
                "review_probability",
                "review_flag",
            ]
        ],
        on="finding_id",
        validate="one_to_one",
    )

    combined.to_csv(
        OUTPUT_DIR / "test_predictions.csv",
        index=False,
    )

    report = {
        "data_provenance": "Synthetic portfolio reconstruction",
        "test_findings": len(test),
        "test_engagements": int(test["engagement_id"].nunique()),
        "ranking": ranking_report,
        "classification": classification_report,
    }

    with (OUTPUT_DIR / "test_metrics.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(report, file, indent=2)

    print("\nFinal evaluation completed successfully.")
    print(f"Reports saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
