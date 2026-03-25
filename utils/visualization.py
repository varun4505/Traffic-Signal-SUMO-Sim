from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from config import CONFIG
from drift_detection import DriftEvent
from models.training import ClassificationResult, PCAComparison


def _ensure_figures_dir() -> None:
    CONFIG.figures_dir.mkdir(parents=True, exist_ok=True)


def plot_model_comparison(results: list[ClassificationResult]) -> Path:
    _ensure_figures_dir()
    output = CONFIG.figures_dir / "model_comparison.png"

    names = [result.model_name for result in results]
    scores = [result.cv_mean_accuracy for result in results]

    plt.figure(figsize=(10, 5))
    plt.bar(names, scores)
    plt.title("Classifier Cross-Validation Accuracy")
    plt.ylabel("Accuracy")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(output)
    plt.close()
    return output


def plot_pca_variance(pca_result: PCAComparison) -> Path:
    _ensure_figures_dir()
    output = CONFIG.figures_dir / "pca_variance.png"

    x_axis = range(1, len(pca_result.cumulative_explained_variance) + 1)
    plt.figure(figsize=(10, 5))
    plt.plot(x_axis, pca_result.cumulative_explained_variance, marker="o")
    plt.title("PCA Cumulative Explained Variance")
    plt.xlabel("Number of Components")
    plt.ylabel("Cumulative Explained Variance")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output)
    plt.close()
    return output


def plot_drift_timeline(events: list[DriftEvent]) -> Path:
    _ensure_figures_dir()
    output = CONFIG.figures_dir / "drift_timeline.png"

    if not events:
        plt.figure(figsize=(10, 3))
        plt.title("Drift Detection Timeline (No Drift Detected)")
        plt.yticks([])
        plt.tight_layout()
        plt.savefig(output)
        plt.close()
        return output

    frame = pd.DataFrame(
        {
            "batch_index": [item.batch_index for item in events],
            "mean_shift": [item.mean_shift_magnitude for item in events],
            "var_shift": [item.variance_ratio for item in events],
            "centroid_shift": [item.centroid_shift for item in events],
        }
    )

    plt.figure(figsize=(10, 5))
    plt.plot(frame["batch_index"], frame["mean_shift"], label="Mean Shift")
    plt.plot(frame["batch_index"], frame["var_shift"], label="Variance Ratio")
    plt.plot(frame["batch_index"], frame["centroid_shift"], label="Centroid Shift")
    plt.title("Drift Signals Over Streaming Batches")
    plt.xlabel("Batch Index")
    plt.ylabel("Signal Magnitude")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output)
    plt.close()
    return output


def plot_signal_improvement(before: dict[str, float], after: dict[str, float]) -> Path:
    _ensure_figures_dir()
    output = CONFIG.figures_dir / "signal_control_improvement.png"

    labels = ["avg_waiting_time", "avg_queue_length"]
    before_vals = [before.get(key, 0.0) for key in labels]
    after_vals = [after.get(key, 0.0) for key in labels]

    x = range(len(labels))
    width = 0.35

    plt.figure(figsize=(8, 5))
    plt.bar([i - width / 2 for i in x], before_vals, width=width, label="Before")
    plt.bar([i + width / 2 for i in x], after_vals, width=width, label="After")
    plt.xticks(list(x), labels)
    plt.ylabel("Metric Value")
    plt.title("Traffic Signal Control Improvement")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output)
    plt.close()
    return output
