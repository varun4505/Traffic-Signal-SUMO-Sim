from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


@dataclass(frozen=True)
class ProjectConfig:
    """Central configuration for paths and modeling parameters."""

    project_root: Path = Path(__file__).resolve().parent
    dataset_path: Path = project_root / "dataset" / "Metro_Interstate_Traffic_Volume.csv"
    artifacts_dir: Path = project_root / "models" / "artifacts"
    figures_dir: Path = project_root / "models" / "figures"
    reports_dir: Path = project_root / "models" / "reports"
    sumo_config_path: Path = project_root / "sumo" / "intersection.sumocfg"

    random_state: int = 42
    test_size: float = 0.2
    cv_folds: int = int(os.getenv("ML_CV_FOLDS", "3"))
    n_jobs: int = int(os.getenv("ML_N_JOBS", "1"))
    fast_mode: bool = _env_bool("ML_FAST_MODE", True)
    max_rows: int = int(os.getenv("ML_MAX_ROWS", "12000"))
    online_batch_size: int = int(os.getenv("ML_ONLINE_BATCH_SIZE", "1000"))
    online_max_batches: int = int(os.getenv("ML_ONLINE_MAX_BATCHES", "8"))
    drift_sample_size: int = int(os.getenv("ML_DRIFT_SAMPLE_SIZE", "2000"))
    sumo_log_interval: int = int(os.getenv("SUMO_LOG_INTERVAL", "60"))
    sumo_scale_traffic: float = float(os.getenv("SUMO_SCALE_TRAFFIC", "1.0"))
    sumo_step_sleep_ms: int = int(os.getenv("SUMO_STEP_SLEEP_MS", "0"))

    drift_mean_threshold: float = 0.5
    drift_var_ratio_threshold: float = 1.8
    drift_centroid_shift_threshold: float = 0.65

    low_traffic_quantile: float = 0.33
    high_traffic_quantile: float = 0.66


CONFIG = ProjectConfig()
