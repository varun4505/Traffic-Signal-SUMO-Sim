from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

from config import CONFIG
from drift_detection import DriftDetector, DriftEvent


@dataclass
class OnlineLearningResult:
    drift_events: list[DriftEvent]
    retrain_count: int
    final_model: BaseEstimator


def stream_batches(
    frame: pd.DataFrame,
    batch_size: int = 500,
) -> list[pd.DataFrame]:
    return [frame.iloc[idx : idx + batch_size] for idx in range(0, len(frame), batch_size)]


def make_pipeline(preprocessor: BaseEstimator) -> Pipeline:
    return Pipeline(
        [
            ("preprocessor", preprocessor),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=220,
                    random_state=CONFIG.random_state,
                    n_jobs=CONFIG.n_jobs,
                ),
            ),
        ]
    )


def online_train_with_drift(
    features: pd.DataFrame,
    target: pd.Series,
    preprocessor: BaseEstimator,
    batch_size: int = 500,
) -> OnlineLearningResult:
    detector = DriftDetector()
    whole_frame = features.copy()
    whole_frame["target"] = target.values

    batches = stream_batches(whole_frame, batch_size=batch_size)
    if CONFIG.fast_mode and len(batches) > CONFIG.online_max_batches:
        batches = batches[: CONFIG.online_max_batches]
    if len(batches) < 2:
        model = make_pipeline(preprocessor)
        model.fit(features, target)
        return OnlineLearningResult(drift_events=[], retrain_count=0, final_model=model)

    train_frame = batches[0]
    X_train = train_frame.drop(columns=["target"])
    y_train = train_frame["target"]

    model = make_pipeline(preprocessor)
    model.fit(X_train, y_train)

    encoded_baseline = model.named_steps["preprocessor"].transform(X_train)
    encoded_baseline_arr = encoded_baseline.toarray() if hasattr(encoded_baseline, "toarray") else encoded_baseline

    if len(encoded_baseline_arr) > CONFIG.drift_sample_size:
        idx = np.random.default_rng(CONFIG.random_state).choice(
            len(encoded_baseline_arr),
            size=CONFIG.drift_sample_size,
            replace=False,
        )
        encoded_baseline_arr = encoded_baseline_arr[idx]

    drift_events: list[DriftEvent] = []
    retrain_count = 0

    seen = train_frame.copy()

    total_batches = max(1, len(batches) - 1)
    for idx, batch in enumerate(batches[1:], start=1):
        print(f"[online] processing batch {idx}/{total_batches}...", flush=True)
        X_batch = batch.drop(columns=["target"])
        transformed = model.named_steps["preprocessor"].transform(X_batch)
        transformed_arr = transformed.toarray() if hasattr(transformed, "toarray") else transformed

        if len(transformed_arr) > CONFIG.drift_sample_size:
            sample_idx = np.random.default_rng(CONFIG.random_state + idx).choice(
                len(transformed_arr),
                size=CONFIG.drift_sample_size,
                replace=False,
            )
            transformed_arr = transformed_arr[sample_idx]

        event = detector.detect(encoded_baseline_arr, transformed_arr, batch_index=idx)
        drift_events.append(event)

        seen = pd.concat([seen, batch], ignore_index=True)

        if event.is_drift:
            retrain_count += 1
            print(f"[online] drift detected at batch {idx} ({event.reason}), retraining...", flush=True)
            X_seen = seen.drop(columns=["target"])
            y_seen = seen["target"]

            # Reinitialize to avoid stale model state during retrain cycles.
            model = make_pipeline(preprocessor)
            model.fit(X_seen, y_seen)

            transformed_seen = model.named_steps["preprocessor"].transform(X_seen)
            encoded_baseline_arr = (
                transformed_seen.toarray() if hasattr(transformed_seen, "toarray") else transformed_seen
            )
            if len(encoded_baseline_arr) > CONFIG.drift_sample_size:
                retrain_idx = np.random.default_rng(CONFIG.random_state + 10_000 + idx).choice(
                    len(encoded_baseline_arr),
                    size=CONFIG.drift_sample_size,
                    replace=False,
                )
                encoded_baseline_arr = encoded_baseline_arr[retrain_idx]

    return OnlineLearningResult(
        drift_events=drift_events,
        retrain_count=retrain_count,
        final_model=model,
    )


def train_test_online_score(
    features: pd.DataFrame,
    target: pd.Series,
    preprocessor: BaseEstimator,
) -> tuple[OnlineLearningResult, float]:
    X_train, X_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=CONFIG.test_size,
        random_state=CONFIG.random_state,
        stratify=target,
    )
    online_result = online_train_with_drift(
        X_train,
        y_train,
        preprocessor,
        batch_size=CONFIG.online_batch_size,
    )
    score = float(online_result.final_model.score(X_test, y_test))
    return online_result, score
