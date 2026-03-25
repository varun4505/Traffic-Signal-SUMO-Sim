from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

from config import CONFIG
from data.preprocessing import prepare_dataset
from models.training import (
    ClusteringResult,
    PCAComparison,
    ClassificationResult,
    RegressionResult,
    compare_pca_performance,
    evaluate_classifiers,
    export_metrics_report,
    run_clustering,
    run_grid_search,
    run_randomized_search,
    save_model,
    train_regression_model,
)
from utils.visualization import plot_model_comparison, plot_pca_variance


@dataclass
class TrainingBundle:
    prepared_features: pd.DataFrame
    classification_results: list[ClassificationResult]
    regression_result: RegressionResult
    pca_result: PCAComparison
    clustering_result: ClusteringResult
    best_model_path: str


def run_training_pipeline(dataset_path: str | None = None) -> TrainingBundle:
    print("[train] loading and preprocessing dataset...", flush=True)
    max_rows = CONFIG.max_rows if CONFIG.fast_mode else None
    prepared, preprocessor = prepare_dataset(dataset_path, max_rows=max_rows)
    print(f"[train] rows loaded: {len(prepared.features)}", flush=True)

    print("[train] evaluating classifiers...", flush=True)
    classification_results = evaluate_classifiers(
        X=prepared.features,
        y=prepared.target_class,
        preprocessor=preprocessor,
    )
    best_clf = classification_results[0]
    print(f"[train] best classifier so far: {best_clf.model_name}", flush=True)

    print("[train] training linear regression...", flush=True)
    regression_result = train_regression_model(
        X=prepared.features,
        y=prepared.target_reg,
        preprocessor=preprocessor,
    )

    print("[train] running grid search...", flush=True)
    grid_search = run_grid_search(
        prepared.features,
        prepared.target_class,
        preprocessor,
        fast_mode=CONFIG.fast_mode,
    )
    print("[train] running randomized search...", flush=True)
    randomized_search = run_randomized_search(
        prepared.features,
        prepared.target_class,
        preprocessor,
        fast_mode=CONFIG.fast_mode,
    )

    # Fit encoder once for PCA and clustering experiments.
    print("[train] running PCA comparison...", flush=True)
    X_train, X_test, y_train, y_test = train_test_split(
        prepared.features,
        prepared.target_class,
        test_size=CONFIG.test_size,
        random_state=CONFIG.random_state,
        stratify=prepared.target_class,
    )
    X_train_encoded = preprocessor.fit_transform(X_train)
    X_test_encoded = preprocessor.transform(X_test)
    X_train_arr = X_train_encoded.toarray() if hasattr(X_train_encoded, "toarray") else X_train_encoded
    X_test_arr = X_test_encoded.toarray() if hasattr(X_test_encoded, "toarray") else X_test_encoded

    pca_result = compare_pca_performance(X_train_arr, X_test_arr, y_train, y_test)

    print("[train] running clustering...", flush=True)
    all_encoded = preprocessor.fit_transform(prepared.features)
    all_arr = all_encoded.toarray() if hasattr(all_encoded, "toarray") else all_encoded
    clustering_result = run_clustering(all_arr)

    print("[train] saving models and reports...", flush=True)
    model_path = save_model(best_clf.estimator, "best_classifier")
    _ = save_model(regression_result.estimator, "linear_regression")
    _ = save_model(grid_search.best_estimator_, "grid_search_best")
    _ = save_model(randomized_search.best_estimator_, "random_search_best")

    _ = export_metrics_report(
        classification_results=classification_results,
        regression_result=regression_result,
        grid_search=grid_search,
        randomized_search=randomized_search,
        pca_result=pca_result,
    )

    _ = plot_model_comparison(classification_results)
    _ = plot_pca_variance(pca_result)
    print("[train] done.", flush=True)

    return TrainingBundle(
        prepared_features=prepared.features,
        classification_results=classification_results,
        regression_result=regression_result,
        pca_result=pca_result,
        clustering_result=clustering_result,
        best_model_path=str(model_path),
    )


if __name__ == "__main__":
    bundle = run_training_pipeline()
    print("Training complete.")
    print(f"Best classifier: {bundle.classification_results[0].model_name}")
    print(f"Best model saved at: {bundle.best_model_path}")
