from __future__ import annotations

import unittest

import pandas as pd

from simulation.adaptive_control import (
    TrafficMetrics,
    evaluate_signal_improvement,
    level_to_duration,
    ml_based_duration,
    rule_based_duration,
)


class StubModel:
    def __init__(self, level: str) -> None:
        self.level = level

    def predict(self, X: pd.DataFrame) -> list[str]:
        return [self.level]


class TestAdaptiveControl(unittest.TestCase):
    def test_rule_based_duration(self) -> None:
        self.assertEqual(rule_based_duration(5), 25)
        self.assertEqual(rule_based_duration(12), 40)
        self.assertEqual(rule_based_duration(30), 55)

    def test_ml_based_duration(self) -> None:
        row = pd.DataFrame([{"hour": 8}])
        self.assertEqual(ml_based_duration(StubModel("Low"), row), 25)
        self.assertEqual(ml_based_duration(StubModel("Medium"), row), 40)
        self.assertEqual(ml_based_duration(StubModel("High"), row), 60)
        self.assertEqual(level_to_duration("Unknown"), 35)

    def test_signal_improvement_aggregation(self) -> None:
        baseline = [
            TrafficMetrics(vehicle_count=10, waiting_time=100, queue_length=6),
            TrafficMetrics(vehicle_count=12, waiting_time=120, queue_length=8),
        ]
        adaptive = [
            TrafficMetrics(vehicle_count=11, waiting_time=80, queue_length=4),
            TrafficMetrics(vehicle_count=13, waiting_time=90, queue_length=5),
        ]

        before, after = evaluate_signal_improvement(baseline, adaptive)
        self.assertAlmostEqual(before["avg_waiting_time"], 110.0)
        self.assertAlmostEqual(after["avg_waiting_time"], 85.0)
        self.assertAlmostEqual(before["avg_queue_length"], 7.0)
        self.assertAlmostEqual(after["avg_queue_length"], 4.5)


if __name__ == "__main__":
    unittest.main()
