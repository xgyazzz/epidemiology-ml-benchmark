"""Unit tests for synthetic cohort generation, imputation, and modeling benchmarks."""

from __future__ import annotations

from pathlib import Path

from epi_ml_benchmark.data import (
    IMPUTE_COLUMNS,
    TARGET_COLUMN,
    generate_synthetic_cohort,
    introduce_mar_missingness,
)
from epi_ml_benchmark.imputation import benchmark_imputers
from epi_ml_benchmark.modeling import benchmark_models
from epi_ml_benchmark.run_experiment import run_all


def test_synthetic_cohort_and_mar_missingness() -> None:
    df = generate_synthetic_cohort(n_samples=400, seed=7)
    assert len(df) == 400
    assert 0.02 < df[TARGET_COLUMN].mean() < 0.50

    masked, flags = introduce_mar_missingness(df, missing_rate=0.2, seed=7)
    for col in IMPUTE_COLUMNS:
        assert int(flags[col].sum()) > 0
        assert int(masked[col].isna().sum()) == int(flags[col].sum())


def test_mice_outperforms_median_on_correlated_biomarkers() -> None:
    df = generate_synthetic_cohort(n_samples=600, seed=42)
    masked, flags = introduce_mar_missingness(df, missing_rate=0.15, seed=42)
    scores, _ = benchmark_imputers(df, masked, flags, seed=42)

    by_name = {s.method: s.overall_rmse for s in scores}
    assert by_name["MICE (Iterative)"] < by_name["Median"]


def test_model_benchmark_produces_valid_auc_and_brier() -> None:
    df = generate_synthetic_cohort(n_samples=500, seed=42)
    scores, roc_data, importance = benchmark_models(df, n_splits=3, seed=42)

    assert len(scores) == 3
    assert scores[0].roc_auc > 0.70
    assert 0.0 < scores[0].brier_score < 0.25
    assert len(roc_data) == 3
    assert "hba1c" in importance


def test_end_to_end_experiment_creates_artifacts(tmp_path: Path) -> None:
    payload = run_all(output_dir=tmp_path, n_samples=400, missing_rate=0.15, seed=42)
    assert payload["n_samples"] == 400
    assert (tmp_path / "metrics.json").exists()
    assert (tmp_path / "imputation_rmse.png").exists()
    assert (tmp_path / "roc_curves.png").exists()
    assert (tmp_path / "feature_importance.png").exists()
