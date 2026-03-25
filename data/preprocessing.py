from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import CONFIG


@dataclass
class PreparedData:
    """Container for model-ready data and metadata."""

    df: pd.DataFrame
    features: pd.DataFrame
    target_class: pd.Series
    target_reg: pd.Series


def load_raw_data(path: str | None = None, max_rows: int | None = None) -> pd.DataFrame:
    csv_path = path if path else str(CONFIG.dataset_path)
    df = pd.read_csv(csv_path)
    if max_rows is not None and max_rows > 0 and len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=CONFIG.random_state).sort_values("date_time")
    return df


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    updated = df.copy()
    updated["date_time"] = pd.to_datetime(updated["date_time"], errors="coerce")
    updated["hour"] = updated["date_time"].dt.hour
    updated["day"] = updated["date_time"].dt.day
    updated["month"] = updated["date_time"].dt.month
    updated["weekday"] = updated["date_time"].dt.weekday
    updated["is_weekend"] = (updated["weekday"] >= 5).astype(int)
    return updated


def create_traffic_level(df: pd.DataFrame) -> pd.DataFrame:
    updated = df.copy()
    low_q = updated["traffic_volume"].quantile(CONFIG.low_traffic_quantile)
    high_q = updated["traffic_volume"].quantile(CONFIG.high_traffic_quantile)

    def categorize(volume: float) -> str:
        if volume <= low_q:
            return "Low"
        if volume <= high_q:
            return "Medium"
        return "High"

    updated["traffic_level"] = updated["traffic_volume"].apply(categorize)
    return updated


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    updated = df.copy()
    updated = updated.dropna(subset=["date_time", "traffic_volume"])  # critical columns
    # Keep only a single holiday marker value for easier encoding
    updated["holiday"] = updated["holiday"].replace("None", "NoHoliday")
    return updated


def split_features_targets(df: pd.DataFrame) -> PreparedData:
    features = df.drop(columns=["traffic_volume", "traffic_level", "date_time"])
    target_class = df["traffic_level"]
    target_reg = df["traffic_volume"]
    return PreparedData(df=df, features=features, target_class=target_class, target_reg=target_reg)


def build_preprocessor(features: pd.DataFrame) -> ColumnTransformer:
    numeric_cols = [
        col
        for col in features.columns
        if pd.api.types.is_numeric_dtype(features[col])
    ]
    categorical_cols = [col for col in features.columns if col not in numeric_cols]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_cols),
            ("cat", categorical_pipeline, categorical_cols),
        ],
        remainder="drop",
    )
    return preprocessor


def prepare_dataset(path: str | None = None, max_rows: int | None = None) -> tuple[PreparedData, ColumnTransformer]:
    raw_df = load_raw_data(path, max_rows=max_rows)
    feature_df = add_time_features(raw_df)
    feature_df = create_traffic_level(feature_df)
    feature_df = clean_data(feature_df)
    prepared = split_features_targets(feature_df)
    preprocessor = build_preprocessor(prepared.features)
    return prepared, preprocessor


def transform_feature_frame(
    preprocessor: ColumnTransformer,
    features: pd.DataFrame,
    fit: bool = False,
) -> np.ndarray:
    if fit:
        return preprocessor.fit_transform(features)
    return preprocessor.transform(features)


def dataframe_from_transformed(preprocessor: ColumnTransformer, matrix: Any) -> pd.DataFrame:
    """Convert transformed feature matrix to DataFrame with generated feature names."""
    names = preprocessor.get_feature_names_out()
    arr = matrix.toarray() if hasattr(matrix, "toarray") else matrix
    return pd.DataFrame(arr, columns=names)
