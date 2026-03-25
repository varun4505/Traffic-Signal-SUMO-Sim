from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.cluster import KMeans

from config import CONFIG


@dataclass
class DriftEvent:
    batch_index: int
    is_drift: bool
    mean_shift_magnitude: float
    variance_ratio: float
    centroid_shift: float
    reason: str


class DriftDetector:
    """Hybrid detector combining statistical drift and cluster centroid movement."""

    def __init__(
        self,
        mean_threshold: float = CONFIG.drift_mean_threshold,
        var_ratio_threshold: float = CONFIG.drift_var_ratio_threshold,
        centroid_shift_threshold: float = CONFIG.drift_centroid_shift_threshold,
        n_clusters: int = 3,
    ) -> None:
        self.mean_threshold = mean_threshold
        self.var_ratio_threshold = var_ratio_threshold
        self.centroid_shift_threshold = centroid_shift_threshold
        self.n_clusters = n_clusters

    def _distribution_shift(
        self,
        baseline: np.ndarray,
        incoming: np.ndarray,
    ) -> tuple[float, float]:
        baseline_mean = baseline.mean(axis=0)
        incoming_mean = incoming.mean(axis=0)
        mean_shift = float(np.linalg.norm(incoming_mean - baseline_mean))

        baseline_var = baseline.var(axis=0) + 1e-9
        incoming_var = incoming.var(axis=0) + 1e-9
        var_ratio = float(np.mean(np.maximum(incoming_var / baseline_var, baseline_var / incoming_var)))

        return mean_shift, var_ratio

    def _kmeans_centroid_shift(self, baseline: np.ndarray, incoming: np.ndarray) -> float:
        k_baseline = KMeans(n_clusters=self.n_clusters, random_state=CONFIG.random_state, n_init=10)
        k_incoming = KMeans(n_clusters=self.n_clusters, random_state=CONFIG.random_state, n_init=10)

        k_baseline.fit(baseline)
        k_incoming.fit(incoming)

        base_centers = np.sort(k_baseline.cluster_centers_, axis=0)
        incoming_centers = np.sort(k_incoming.cluster_centers_, axis=0)
        return float(np.linalg.norm(incoming_centers - base_centers))

    def detect(self, baseline: np.ndarray, incoming: np.ndarray, batch_index: int) -> DriftEvent:
        mean_shift, var_ratio = self._distribution_shift(baseline, incoming)
        centroid_shift = self._kmeans_centroid_shift(baseline, incoming)

        reasons: list[str] = []
        if mean_shift > self.mean_threshold:
            reasons.append("mean_shift")
        if var_ratio > self.var_ratio_threshold:
            reasons.append("variance_shift")
        if centroid_shift > self.centroid_shift_threshold:
            reasons.append("centroid_shift")

        return DriftEvent(
            batch_index=batch_index,
            is_drift=bool(reasons),
            mean_shift_magnitude=mean_shift,
            variance_ratio=var_ratio,
            centroid_shift=centroid_shift,
            reason=",".join(reasons) if reasons else "no_drift",
        )
