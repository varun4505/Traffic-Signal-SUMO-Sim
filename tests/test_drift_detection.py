from __future__ import annotations

import unittest

import numpy as np

from drift_detection import DriftDetector


class TestDriftDetection(unittest.TestCase):
    def test_no_drift_for_similar_batches(self) -> None:
        rng = np.random.default_rng(42)
        baseline = rng.normal(loc=0.0, scale=1.0, size=(300, 5))
        incoming = rng.normal(loc=0.02, scale=1.0, size=(300, 5))

        detector = DriftDetector(
            mean_threshold=2.0,
            var_ratio_threshold=3.0,
            centroid_shift_threshold=3.0,
            n_clusters=3,
        )
        event = detector.detect(baseline, incoming, batch_index=1)
        self.assertFalse(event.is_drift)

    def test_detects_mean_shift_drift(self) -> None:
        rng = np.random.default_rng(7)
        baseline = rng.normal(loc=0.0, scale=1.0, size=(300, 5))
        incoming = rng.normal(loc=5.0, scale=1.0, size=(300, 5))

        detector = DriftDetector(
            mean_threshold=0.5,
            var_ratio_threshold=10.0,
            centroid_shift_threshold=10.0,
            n_clusters=3,
        )
        event = detector.detect(baseline, incoming, batch_index=2)
        self.assertTrue(event.is_drift)
        self.assertIn("mean_shift", event.reason)


if __name__ == "__main__":
    unittest.main()
