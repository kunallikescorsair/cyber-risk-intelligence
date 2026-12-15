import numpy as np
import pandas as pd


def precision_at_k(
    labels: np.ndarray,
    k: int,
) -> float:
    top_k = labels[:k]

    if len(top_k) == 0:
        return 0.0

    return float(np.mean(top_k >= 3))


def recall_at_k(
    labels: np.ndarray,
    k: int,
) -> float:
    total_relevant = np.sum(labels >= 3)

    if total_relevant == 0:
        return 0.0

    retrieved_relevant = np.sum(labels[:k] >= 3)

    return float(retrieved_relevant / total_relevant)


def dcg_at_k(
    labels: np.ndarray,
    k: int,
) -> float:
    relevance = np.asarray(
        labels[:k],
        dtype=float,
    )

    gains = np.power(2.0, relevance) - 1
    discounts = np.log2(np.arange(2, len(relevance) + 2))

    return float(np.sum(gains / discounts))


def ndcg_at_k(
    labels: np.ndarray,
    k: int,
) -> float:
    actual_dcg = dcg_at_k(labels, k)

    ideal_labels = np.sort(labels)[::-1]
    ideal_dcg = dcg_at_k(ideal_labels, k)

    if ideal_dcg == 0:
        return 0.0

    return actual_dcg / ideal_dcg


def evaluate_ranking(
    df: pd.DataFrame,
    score_column: str,
) -> dict[str, float]:
    if df.empty:
        raise ValueError("Cannot evaluate an empty dataset.")

    if not df["final_priority"].isin(range(5)).all():
        raise ValueError("Invalid priority labels.")

    if not np.isfinite(df[score_column]).all():
        raise ValueError("Invalid ranking scores.")

    results = []

    for _, engagement in df.groupby("engagement_id"):
        ranked = engagement.sort_values(
            [score_column, "finding_id"],
            ascending=[False, True],
        )

        labels = ranked["final_priority"].to_numpy()

        results.append(
            {
                "precision_at_5": precision_at_k(labels, 5),
                "precision_at_10": precision_at_k(labels, 10),
                "recall_at_10": recall_at_k(labels, 10),
                "ndcg_at_5": ndcg_at_k(labels, 5),
                "ndcg_at_10": ndcg_at_k(labels, 10),
                "ndcg_at_20": ndcg_at_k(labels, 20),
            }
        )

    return {key: float(value) for key, value in pd.DataFrame(results).mean().items()}
