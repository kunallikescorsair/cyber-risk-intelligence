import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import URL, create_engine, text

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

FEATURE_COLUMNS = [
    "cvss_base_score",
    "cvss_version",
    "cwe_id",
    "initial_severity",
    "asset_criticality",
    "asset_type",
    "asset_environment",
    "internet_facing",
    "sensitive_data_present",
    "authentication_required",
    "exploitability_score",
    "compensating_controls",
    "evidence_quality",
    "detection_source",
    "suspected_duplicate_count",
    "affected_component_count",
    "known_exploitation",
    "finding_age_days",
]

TARGET_COLUMNS = [
    "final_priority",
    "review_required",
]

DATE_COLUMNS = [
    "started_at",
    "completed_at",
    "detected_at",
    "snapshot_at",
    "reviewed_at",
]


def extract_dataset() -> pd.DataFrame:
    load_dotenv(PROJECT_ROOT / ".env")

    database_url = URL.create(
        drivername="postgresql+psycopg",
        username=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
        host=os.environ["POSTGRES_HOST"],
        port=int(os.environ["POSTGRES_PORT"]),
        database=os.environ["POSTGRES_DB"],
    )

    engine = create_engine(database_url)

    query = (PROJECT_ROOT / "sql" / "transformations.sql").read_text(encoding="utf-8")

    try:
        with engine.connect() as connection:
            dataframe = pd.read_sql_query(
                text(query),
                connection,
                parse_dates=DATE_COLUMNS,
            )
    finally:
        engine.dispose()

    return dataframe


def validate_dataset(dataframe: pd.DataFrame) -> None:
    required = FEATURE_COLUMNS + TARGET_COLUMNS + DATE_COLUMNS

    missing_columns = set(required) - set(dataframe.columns)

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    if dataframe.empty:
        raise ValueError("Dataset is empty.")

    if not dataframe["finding_id"].is_unique:
        raise ValueError("Duplicate finding IDs detected.")

    if dataframe[TARGET_COLUMNS + DATE_COLUMNS].isna().any().any():
        raise ValueError("Missing labels or timestamps detected.")

    if not dataframe["final_priority"].isin(range(5)).all():
        raise ValueError("Invalid priority labels.")

    if not dataframe["review_required"].isin([0, 1]).all():
        raise ValueError("Invalid review labels.")

    if (dataframe["finding_age_days"] < 0).any():
        raise ValueError("Negative finding age detected.")

    valid_dates = (
        (dataframe["started_at"] <= dataframe["detected_at"])
        & (dataframe["detected_at"] <= dataframe["snapshot_at"])
        & (dataframe["snapshot_at"] < dataframe["reviewed_at"])
        & (dataframe["reviewed_at"] <= dataframe["completed_at"])
    )

    if not valid_dates.all():
        raise ValueError("Temporal integrity validation failed.")

    print("Dataset validation passed.")


def chronological_split(
    dataframe: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    engagements = (
        dataframe[["engagement_id", "started_at"]]
        .drop_duplicates()
        .sort_values(["started_at", "engagement_id"])
        .reset_index(drop=True)
    )

    if not engagements["engagement_id"].is_unique:
        raise ValueError("Inconsistent engagement start dates.")

    n_engagements = len(engagements)

    train_end = int(n_engagements * 0.70)
    validation_end = train_end + int(n_engagements * 0.15)

    groups = {
        "train": engagements.iloc[:train_end],
        "validation": engagements.iloc[train_end:validation_end],
        "test": engagements.iloc[validation_end:],
    }

    splits = {}

    for name, group in groups.items():
        engagement_ids = group["engagement_id"]

        splits[name] = dataframe[dataframe["engagement_id"].isin(engagement_ids)].copy()

        if splits[name].empty:
            raise ValueError(f"Empty {name} split.")

    # Ensure labels are available before the next period.

    boundaries = [
        ("train", "validation"),
        ("validation", "test"),
    ]

    for earlier, later in boundaries:
        last_review = splits[earlier]["reviewed_at"].max()
        next_start = splits[later]["started_at"].min()

        if last_review >= next_start:
            raise ValueError(f"Temporal leakage between {earlier} and {later}.")

    return splits


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Extracting data from PostgreSQL...")

    dataframe = extract_dataset()

    print(f"Extracted records: {len(dataframe):,}")
    print(f"Input features: {len(FEATURE_COLUMNS)}")

    validate_dataset(dataframe)

    print("\nMissing values:")

    missing = dataframe[FEATURE_COLUMNS].isna().sum()
    print(missing[missing > 0].to_string())

    splits = chronological_split(dataframe)

    print("\nChronological dataset split:")

    for name, subset in splits.items():
        output_path = OUTPUT_DIR / f"{name}.csv"

        subset.to_csv(output_path, index=False)

        print(
            f"{name:<12} "
            f"{len(subset):>7,} findings | "
            f"{subset['engagement_id'].nunique():>2} engagements"
        )

        print(
            f"  Period: "
            f"{subset['started_at'].min().date()} to "
            f"{subset['completed_at'].max().date()}"
        )

        print(f"  Review rate: {subset['review_required'].mean():.2%}")

    print("\nData preparation completed successfully.")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
