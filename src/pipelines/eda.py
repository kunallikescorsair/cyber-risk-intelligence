from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.pipelines.prepare_dataset import FEATURE_COLUMNS

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "train.csv"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "eda"

PRIORITY_NAMES = {
    0: "Informational",
    1: "Low",
    2: "Medium",
    3: "High",
    4: "Critical",
}

PRIORITY_ORDER = list(PRIORITY_NAMES.values())

PRIORITY_COLORS = [
    "#94a3b8",
    "#65a30d",
    "#ca8a04",
    "#ea580c",
    "#b91c1c",
]

SEVERITY_ORDER = PRIORITY_ORDER


def save_plot(filename: str) -> None:
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / filename,
        dpi=150,
        bbox_inches="tight",
    )
    plt.close()


def analyse_dataset(df: pd.DataFrame) -> None:
    print("TRAINING DATASET OVERVIEW")
    print("-" * 50)

    print(f"Records: {len(df):,}")
    print(f"Columns: {len(df.columns)}")
    print(f"Input features: {len(FEATURE_COLUMNS)}")
    print(f"Engagements: {df['engagement_id'].nunique()}")
    print(f"Duplicate findings: {df['finding_id'].duplicated().sum()}")

    print("\nMissing values:")

    missing = pd.DataFrame(
        {
            "missing_count": df[FEATURE_COLUMNS].isna().sum(),
            "missing_percent": df[FEATURE_COLUMNS].isna().mean() * 100,
        }
    )

    missing = missing.sort_values(
        "missing_percent",
        ascending=False,
    )

    print(missing[missing["missing_count"] > 0].to_string())

    missing.to_csv(OUTPUT_DIR / "missing_values.csv")

    print("\nNumerical feature summary:")

    numerical_summary = (
        df[FEATURE_COLUMNS].select_dtypes(include="number").describe().transpose()
    )

    print(numerical_summary.round(3).to_string())

    numerical_summary.to_csv(OUTPUT_DIR / "numerical_summary.csv")

    print("\nFinal priority distribution:")

    priority = (
        df["final_priority"]
        .map(PRIORITY_NAMES)
        .value_counts()
        .reindex(PRIORITY_ORDER, fill_value=0)
    )

    print(priority.to_string())

    print("\nReview classification distribution:")
    print(df["review_required"].value_counts().to_string())

    print(f"\nReview rate: {df['review_required'].mean():.2%}")

    print("\nReview rate by detection source:")

    review_by_source = (
        df.groupby("detection_source")["review_required"]
        .agg(["count", "mean"])
        .rename(
            columns={
                "count": "findings",
                "mean": "review_rate",
            }
        )
    )

    print(review_by_source.round(4).to_string())

    review_by_source.to_csv(OUTPUT_DIR / "review_by_source.csv")


def create_visualisations(df: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid")

    # 1. Final priority distribution

    plt.figure(figsize=(9, 5))

    counts = (
        df["final_priority"]
        .map(PRIORITY_NAMES)
        .value_counts()
        .reindex(PRIORITY_ORDER, fill_value=0)
    )

    bars = plt.bar(
        counts.index,
        counts.values,
        color=PRIORITY_COLORS,
    )

    plt.bar_label(bars, padding=3)
    plt.title("Final Consultant Priority Distribution")
    plt.xlabel("Final Priority")
    plt.ylabel("Number of Findings")

    save_plot("01_priority_distribution.png")

    # 2. Review classification distribution

    plt.figure(figsize=(7, 5))

    counts = df["review_required"].value_counts().reindex([0, 1], fill_value=0)

    bars = plt.bar(
        ["Confirmed", "Requires Review"],
        counts.values,
        color=["#0d9488", "#d97706"],
    )

    plt.bar_label(bars, padding=3)
    plt.title("Review Classification Distribution")
    plt.ylabel("Number of Findings")

    save_plot("02_review_distribution.png")

    # 3. CVSS distribution

    plt.figure(figsize=(9, 5))

    sns.histplot(
        df["cvss_base_score"].dropna(),
        bins=20,
        kde=True,
        color="#2563eb",
    )

    plt.title("CVSS Base Score Distribution")
    plt.xlabel("CVSS Base Score")
    plt.ylabel("Number of Findings")

    save_plot("03_cvss_distribution.png")

    # 4. CVSS severity versus consultant priority

    plt.figure(figsize=(10, 6))

    severity_priority = pd.crosstab(
        df["initial_severity"],
        df["final_priority"].map(PRIORITY_NAMES),
        normalize="index",
    )

    severity_priority = severity_priority.reindex(
        index=SEVERITY_ORDER,
        columns=PRIORITY_ORDER,
        fill_value=0,
    )

    sns.heatmap(
        severity_priority,
        annot=True,
        fmt=".1%",
        cmap="Blues",
    )

    plt.title("Initial Severity vs Final Consultant Priority")
    plt.xlabel("Final Priority")
    plt.ylabel("Initial Severity")

    save_plot("04_severity_vs_priority.png")

    # 5. Asset criticality versus final priority

    plt.figure(figsize=(9, 5))

    sns.boxplot(
        data=df,
        x="asset_criticality",
        y="final_priority",
        color="#2563eb",
    )

    plt.title("Asset Criticality vs Final Priority")
    plt.xlabel("Asset Criticality")
    plt.ylabel("Final Priority")

    save_plot("05_criticality_vs_priority.png")

    # 6. Review rate by detection source

    plt.figure(figsize=(9, 5))

    review_rates = (
        df.groupby("detection_source")["review_required"]
        .mean()
        .sort_values(ascending=False)
        * 100
    )

    bars = plt.bar(
        review_rates.index,
        review_rates.values,
        color="#d97706",
    )

    plt.bar_label(bars, fmt="%.1f%%", padding=3)
    plt.title("Review Rate by Detection Source")
    plt.ylabel("Review Rate (%)")

    save_plot("06_review_by_source.png")

    # 7. Missing feature values

    plt.figure(figsize=(9, 5))

    missing = df[FEATURE_COLUMNS].isna().mean() * 100
    missing = missing[missing > 0].sort_values()

    if not missing.empty:
        bars = plt.barh(
            missing.index,
            missing.values,
            color="#64748b",
        )

        plt.bar_label(bars, fmt="%.2f%%", padding=3)
        plt.xlim(0, missing.max() * 1.25)
    else:
        plt.text(0.5, 0.5, "No missing values", ha="center")

    plt.title("Missing Feature Values")
    plt.xlabel("Missing Values (%)")

    save_plot("07_missing_values.png")

    # 8. Numerical correlation matrix

    numerical = df[
        FEATURE_COLUMNS + ["final_priority", "review_required"]
    ].select_dtypes(include="number")

    correlation = numerical.corr(method="spearman")

    plt.figure(figsize=(14, 11))

    sns.heatmap(
        correlation,
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 8},
    )

    plt.title("Spearman Feature Correlation Matrix")

    save_plot("08_correlation_matrix.png")

    correlation.to_csv(OUTPUT_DIR / "correlation_matrix.csv")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    dataframe = pd.read_csv(DATA_PATH)

    analyse_dataset(dataframe)
    create_visualisations(dataframe)

    print("\nEDA completed successfully.")
    print(f"Reports saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
