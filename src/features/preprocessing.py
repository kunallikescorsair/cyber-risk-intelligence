import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.pipelines.prepare_dataset import FEATURE_COLUMNS

CATEGORICAL_COLUMNS = [
    "cvss_version",
    "cwe_id",
    "initial_severity",
    "asset_type",
    "asset_environment",
    "detection_source",
]

NUMERICAL_COLUMNS = [
    column for column in FEATURE_COLUMNS if column not in CATEGORICAL_COLUMNS
]


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    features = df[FEATURE_COLUMNS].copy()

    for column in CATEGORICAL_COLUMNS:
        values = features[column].astype("string")
        features[column] = values.astype(object).where(
            values.notna(),
            np.nan,
        )

    for column in NUMERICAL_COLUMNS:
        features[column] = pd.to_numeric(features[column])

    return features


def build_preprocessor() -> ColumnTransformer:
    numerical_pipeline = Pipeline(
        [
            (
                "imputer",
                SimpleImputer(
                    strategy="median",
                    add_indicator=True,
                    keep_empty_features=True,
                ),
            ),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        [
            (
                "imputer",
                SimpleImputer(
                    strategy="constant",
                    fill_value="__MISSING__",
                    keep_empty_features=True,
                ),
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        [
            (
                "numerical",
                numerical_pipeline,
                NUMERICAL_COLUMNS,
            ),
            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL_COLUMNS,
            ),
        ]
    )
