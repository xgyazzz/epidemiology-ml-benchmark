"""Unit tests for synthetic cohort generation, imputation, and modeling benchmarks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from epi_ml_benchmark.data import (
    IMPUTE_COLUMNS,
    TARGET_COLUMN,
    generate_synthetic_cohort,
    introduce_mar_missingness,
)
from epi_ml_benchmark.imputation import benchmark_imputers
from epi_ml_benchmark.modeling import (
    benchmark_models,
    compute_calibration_slope_intercept,
    compute_expected_calibration_error,
)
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


def test_expected_calibration_error_perfect_and_miscalibrated() -> None:
    y_true_perfect = np.array([0, 0, 1, 1, 0, 1, 0, 1], dtype=float)
    y_prob_perfect = np.array([0.0, 0.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.5], dtype=float)
    assert compute_expected_calibration_error(y_true_perfect, y_prob_perfect, n_bins=5) == 0.0

    y_true_bad = np.array([0, 0, 0, 0, 1], dtype=float)
    y_prob_bad = np.array([0.9, 0.9, 0.9, 0.9, 0.9], dtype=float)
    ece_bad = compute_expected_calibration_error(y_true_bad, y_prob_bad, n_bins=10)
    assert np.isclose(ece_bad, 0.7)


def test_expected_calibration_error_input_validation() -> None:
    with pytest.raises(ValueError, match="n_bins"):
        compute_expected_calibration_error(np.array([0, 1]), np.array([0.1, 0.9]), n_bins=0)

    with pytest.raises(ValueError, match="same length"):
        compute_expected_calibration_error(np.array([0, 1]), np.array([0.5]))

    with pytest.raises(ValueError, match="same length"):
        compute_expected_calibration_error(np.array([]), np.array([]))

    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        compute_expected_calibration_error(np.array([0, 1]), np.array([-0.1, 0.9]))


def test_calibration_slope_intercept_ideal_and_miscalibrated() -> None:
    rng = np.random.default_rng(123)
    logits = rng.normal(0.0, 1.2, size=4000)
    p_true = 1.0 / (1.0 + np.exp(-logits))
    y_true = rng.binomial(1, p_true)

    intercept, slope = compute_calibration_slope_intercept(y_true, p_true)
    assert abs(intercept) < 0.15
    assert 0.85 < slope < 1.15

    # Overconfident predictions (predicted logits scaled by 2x -> true calibration slope ~ 0.5)
    p_overconf = 1.0 / (1.0 + np.exp(-2.0 * logits))
    _, slope_overconf = compute_calibration_slope_intercept(y_true, p_overconf)
    assert 0.40 < slope_overconf < 0.65

    # Systematic overprediction (predicted logits shifted +1.0 -> negative intercept ~ -1.0)
    p_overpred = 1.0 / (1.0 + np.exp(-(logits + 1.0)))
    intercept_overpred, _ = compute_calibration_slope_intercept(y_true, p_overpred)
    assert intercept_overpred < -0.75


def test_calibration_slope_intercept_input_validation() -> None:
    with pytest.raises(ValueError, match="both binary classes"):
        compute_calibration_slope_intercept(np.array([0, 0, 0]), np.array([0.1, 0.2, 0.3]))

    with pytest.raises(ValueError, match="non-zero variance"):
        compute_calibration_slope_intercept(np.array([0, 1, 0]), np.array([0.5, 0.5, 0.5]))

    with pytest.raises(ValueError, match="finite"):
        compute_calibration_slope_intercept(np.array([0, 1]), np.array([np.nan, 0.5]))

    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        compute_calibration_slope_intercept(np.array([0, 1]), np.array([-0.1, 0.9]))


def test_model_benchmark_produces_valid_auc_brier_and_ece() -> None:
    df = generate_synthetic_cohort(n_samples=500, seed=42)
    scores, roc_data, calibration_data, importance = benchmark_models(df, n_splits=3, seed=42)

    assert len(scores) == 3
    assert scores[0].roc_auc > 0.70
    assert 0.0 < scores[0].brier_score < 0.25
    assert 0.0 <= scores[0].ece < 0.25
    assert abs(scores[0].calibration_intercept) < 0.5
    assert 0.5 < scores[0].calibration_slope < 1.5
    assert len(roc_data) == 3
    assert len(calibration_data) == 3
    assert "hba1c" in importance


def test_end_to_end_experiment_creates_artifacts(tmp_path: Path) -> None:
    payload = run_all(output_dir=tmp_path, n_samples=400, missing_rate=0.15, seed=42)
    assert payload["n_samples"] == 400
    assert (tmp_path / "metrics.json").exists()
    assert (tmp_path / "imputation_rmse.png").exists()
    assert (tmp_path / "roc_curves.png").exists()
    assert (tmp_path / "calibration_curve.png").exists()
    assert (tmp_path / "feature_importance.png").exists()
