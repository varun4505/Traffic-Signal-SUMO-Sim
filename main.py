from __future__ import annotations

import os

import joblib

from config import CONFIG
from data.preprocessing import prepare_dataset
from simulation.adaptive_control import evaluate_signal_improvement
from simulation.online_learning import train_test_online_score
from sumo_integration import SumoTrafficController
from train import run_training_pipeline
from utils.visualization import plot_drift_timeline, plot_signal_improvement


def main() -> None:
    print("=== Self-Adaptive Traffic Signal Control Project ===")
    print(
        f"Run profile: fast_mode={CONFIG.fast_mode}, cv_folds={CONFIG.cv_folds}, "
        f"n_jobs={CONFIG.n_jobs}, max_rows={CONFIG.max_rows if CONFIG.fast_mode else 'all'}",
        flush=True,
    )

    # 1) Offline training and evaluation.
    print("[main] stage 1/3: offline training", flush=True)
    training_bundle = run_training_pipeline()
    best = training_bundle.classification_results[0]
    print(f"Best classifier: {best.model_name}", flush=True)
    print(f"CV accuracy: {best.cv_mean_accuracy:.4f}", flush=True)
    print(f"Precision: {best.precision_macro:.4f} | Recall: {best.recall_macro:.4f}", flush=True)

    # 2) Online learning + drift detection.
    print("[main] stage 2/3: online drift monitoring", flush=True)
    max_rows = CONFIG.max_rows if CONFIG.fast_mode else None
    prepared, preprocessor = prepare_dataset(max_rows=max_rows)
    online_result, online_score = train_test_online_score(
        features=prepared.features,
        target=prepared.target_class,
        preprocessor=preprocessor,
    )
    print(f"Online validation accuracy: {online_score:.4f}", flush=True)
    print(f"Drift events detected: {sum(1 for ev in online_result.drift_events if ev.is_drift)}", flush=True)
    print(f"Retraining triggered: {online_result.retrain_count}", flush=True)

    drift_plot = plot_drift_timeline(online_result.drift_events)
    print(f"Drift timeline plot: {drift_plot}", flush=True)

    # 3) SUMO simulation integration.
    try:
        print("[main] stage 3/3: SUMO baseline vs adaptive control", flush=True)
        model = joblib.load(training_bundle.best_model_path)
        sumo_cfg = os.environ.get("SUMO_CFG", str(CONFIG.sumo_config_path))
        gui_enabled = os.environ.get("SUMO_GUI", "0").strip().lower() in {"1", "true", "yes", "on"}
        print(f"SUMO GUI enabled: {gui_enabled}", flush=True)
        print(f"SUMO config: {sumo_cfg}", flush=True)
        controller = SumoTrafficController(sumo_cfg_path=CONFIG.project_root / sumo_cfg, gui=gui_enabled)

        baseline_run = controller.run(mode="baseline")
        adaptive_run = controller.run(mode="ml", model=model)

        before_metrics, after_metrics = evaluate_signal_improvement(
            baseline=baseline_run.metrics,
            adaptive=adaptive_run.metrics,
        )
        improvement_plot = plot_signal_improvement(before_metrics, after_metrics)

        print("SUMO baseline metrics:", before_metrics, flush=True)
        print("SUMO adaptive metrics:", after_metrics, flush=True)
        print(f"Signal improvement plot: {improvement_plot}", flush=True)

    except Exception as exc:
        print("SUMO run skipped due to configuration issue.", flush=True)
        print(f"Reason: {exc}", flush=True)
        print("Install SUMO and set SUMO_HOME to enable simulation-based control.", flush=True)

    print("=== Pipeline completed ===")


if __name__ == "__main__":
    main()
