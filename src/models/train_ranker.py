import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.evaluation.ranking_metrics import evaluate_ranking
from src.features.preprocessing import (
    build_preprocessor,
    prepare_features,
)
from src.scoring.baseline import (
    calculate_rule_score,
    rank_findings,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "ranking"

SEED = 42
PAIRS_PER_ENGAGEMENT = 1500

HYBRID_WEIGHTS = {
    "rule_based": 0.0,
    "hybrid_25": 0.25,
    "hybrid_50": 0.50,
    "hybrid_75": 0.75,
    "pairwise_ml": 1.0,
}


def create_training_pairs(
    features: np.ndarray,
    metadata: pd.DataFrame,
    pairs_per_engagement: int = PAIRS_PER_ENGAGEMENT,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray]:
    if len(features) != len(metadata):
        raise ValueError("Feature and metadata lengths differ.")

    rng = np.random.default_rng(seed)

    feature_pairs = []
    target_pairs = []

    priorities = metadata["final_priority"].to_numpy()

    for indices in metadata.groupby("engagement_id").indices.values():
        if len(indices) < 2:
            continue

        left = rng.choice(
            indices,
            size=pairs_per_engagement,
            replace=True,
        )

        right = rng.choice(
            indices,
            size=pairs_per_engagement,
            replace=True,
        )

        # Ignore comparisons with identical priorities.
        valid = priorities[left] != priorities[right]

        left = left[valid]
        right = right[valid]

        if len(left) == 0:
            continue

        differences = features[left] - features[right]

        labels = (priorities[left] > priorities[right]).astype(int)

        # Include reversed comparisons for symmetry.
        feature_pairs.extend(
            [
                differences,
                -differences,
            ]
        )

        target_pairs.extend(
            [
                labels,
                1 - labels,
            ]
        )

    if not feature_pairs:
        raise ValueError("No valid training pairs generated.")

    return (
        np.vstack(feature_pairs),
        np.concatenate(target_pairs),
    )


def percentile_scores(
    df: pd.DataFrame,
    score_column: str,
) -> pd.Series:
    if not np.isfinite(df[score_column]).all():
        raise ValueError("Invalid ranking scores.")

    return (
        df.groupby("engagement_id")[score_column].rank(method="average", pct=True) * 10
    )


def calculate_hybrid_score(
    df: pd.DataFrame,
    alpha: float,
) -> pd.Series:
    if not 0 <= alpha <= 1:
        raise ValueError("Alpha must be between 0 and 1.")

    rule_scores = percentile_scores(
        df,
        "rule_based_score",
    )

    ml_scores = percentile_scores(
        df,
        "ml_ranking_score",
    )

    return ((1 - alpha) * rule_scores + alpha * ml_scores).rename("hybrid_score")


def select_ranking_model(
    results: dict[str, dict[str, float]],
) -> str:
    baseline = results["rule_based"]

    eligible = ["rule_based"]

    for name in [
        "hybrid_25",
        "hybrid_50",
        "hybrid_75",
    ]:
        metrics = results[name]

        improves_ndcg = metrics["ndcg_at_10"] > baseline["ndcg_at_10"] + 1e-9

        maintains_precision = (
            metrics["precision_at_10"] >= baseline["precision_at_10"] - 1e-9
        )

        if improves_ndcg and maintains_precision:
            eligible.append(name)

    return max(
        eligible,
        key=lambda name: (
            results[name]["ndcg_at_10"],
            -HYBRID_WEIGHTS[name],
        ),
    )


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(
        DATA_DIR / "train.csv",
        dtype={"cvss_version": "string"},
    )

    validation = pd.read_csv(
        DATA_DIR / "validation.csv",
        dtype={"cvss_version": "string"},
    )

    print("Training statistical ranking model...")
    print(f"Training findings: {len(train):,}")
    print(f"Validation findings: {len(validation):,}")

    # Fit preprocessing exclusively on training data.
    preprocessor = build_preprocessor()

    x_train = preprocessor.fit_transform(prepare_features(train))

    x_validation = preprocessor.transform(prepare_features(validation))

    print(f"Transformed features: {x_train.shape[1]}")

    # Generate within-engagement training comparisons.
    x_pairs, y_pairs = create_training_pairs(
        x_train,
        train,
    )

    print(f"Pairwise training examples: {len(y_pairs):,}")

    model = LogisticRegression(
        alpha=1.0,
        fit_intercept=False,
        max_iter=1000,
        random_state=SEED,
    )

    model.fit(x_pairs, y_pairs)

    print(f"Training iterations: {model.n_iter_[0]}")

    # Score individual validation findings.
    validation["rule_based_score"] = calculate_rule_score(validation)

    validation["ml_ranking_score"] = model.decision_function(x_validation)

    results = {}

    print("\nVALIDATION MODEL COMPARISON")
    print("-" * 65)

    print(f"{'Model':<20}{'P@5':>10}{'P@10':>10}{'NDCG@10':>12}")

    for name, alpha in HYBRID_WEIGHTS.items():
        column = f"score_{name}"

        validation[column] = calculate_hybrid_score(
            validation,
            alpha,
        )

        metrics = evaluate_ranking(
            validation,
            column,
        )

        results[name] = metrics

        print(
            f"{name:<20}"
            f"{metrics['precision_at_5']:>10.4f}"
            f"{metrics['precision_at_10']:>10.4f}"
            f"{metrics['ndcg_at_10']:>12.4f}"
        )

    # Select the operational candidate using validation only.
    selected_model = select_ranking_model(results)
    selected_alpha = HYBRID_WEIGHTS[selected_model]

    baseline_ndcg = results["rule_based"]["ndcg_at_10"]
    selected_ndcg = results[selected_model]["ndcg_at_10"]

    improvement = (selected_ndcg - baseline_ndcg) / baseline_ndcg * 100

    print(f"\nSelected model: {selected_model}")
    print(f"Rule-based weight: {1 - selected_alpha:.0%}")
    print(f"ML weight: {selected_alpha:.0%}")

    print(f"Relative NDCG@10 improvement: {improvement:.2f}%")

    validation["hybrid_score"] = calculate_hybrid_score(
        validation,
        selected_alpha,
    )

    ranked = rank_findings(
        validation,
        score_column="hybrid_score",
    )

    ranked.to_csv(
        OUTPUT_DIR / "validation_rankings.csv",
        index=False,
    )

    # Save learned coefficients for interpretability.
    coefficients = pd.DataFrame(
        {
            "feature": preprocessor.get_feature_names_out(),
            "coefficient": model.coef_[0],
        }
    )

    coefficients["absolute_coefficient"] = coefficients["coefficient"].abs()

    coefficients = coefficients.sort_values(
        "absolute_coefficient",
        ascending=False,
    )

    coefficients.to_csv(
        OUTPUT_DIR / "learned_coefficients.csv",
        index=False,
    )

    print("\nTop 10 learned coefficients:")
    print(coefficients.head(10).to_string(index=False))

    # Save fitted components and selected configuration.
    artifact = {
        "preprocessor": preprocessor,
        "model": model,
        "selected_model": selected_model,
        "alpha": selected_alpha,
        "model_version": "ranker-v1",
    }

    joblib.dump(
        artifact,
        MODEL_DIR / "ranking_model.joblib",
    )

    report = {
        "selected_model": selected_model,
        "selected_alpha": selected_alpha,
        "training_findings": len(train),
        "validation_findings": len(validation),
        "training_pairs": len(y_pairs),
        "relative_ndcg_improvement_percent": improvement,
        "metrics": results,
    }

    with (OUTPUT_DIR / "validation_metrics.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(report, file, indent=2)

    print("\nRanking model training completed successfully.")
    print(f"Model saved to: {MODEL_DIR / 'ranking_model.joblib'}")
    print(f"Reports saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
