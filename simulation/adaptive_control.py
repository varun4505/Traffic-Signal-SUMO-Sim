from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import pandas as pd


class LevelPredictor(Protocol):
    def predict(self, X: pd.DataFrame) -> list[str] | pd.Series:
        ...


@dataclass
class TrafficMetrics:
    vehicle_count: float
    waiting_time: float
    queue_length: float


def rule_based_duration(vehicle_count: float) -> int:
    if vehicle_count >= 20:
        return 55
    if vehicle_count >= 10:
        return 40
    return 25


def level_to_duration(level: str) -> int:
    mapping = {
        "High": 60,
        "Medium": 40,
        "Low": 25,
    }
    return mapping.get(level, 35)


def ml_based_duration(model: LevelPredictor, feature_row: pd.DataFrame) -> int:
    prediction = model.predict(feature_row)
    value = prediction[0] if hasattr(prediction, "__getitem__") else "Medium"
    return level_to_duration(str(value))


def evaluate_signal_improvement(
    baseline: list[TrafficMetrics],
    adaptive: list[TrafficMetrics],
) -> tuple[dict[str, float], dict[str, float]]:
    def aggregate(items: list[TrafficMetrics]) -> dict[str, float]:
        if not items:
            return {"avg_waiting_time": 0.0, "avg_queue_length": 0.0}
        return {
            "avg_waiting_time": sum(x.waiting_time for x in items) / len(items),
            "avg_queue_length": sum(x.queue_length for x in items) / len(items),
        }

    return aggregate(baseline), aggregate(adaptive)
