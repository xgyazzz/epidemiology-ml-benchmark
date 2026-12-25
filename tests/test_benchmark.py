"""Unit tests for synthetic cohort generation, imputation, and modeling benchmarks."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from epi_ml_benchmark.data import (
    IMPUTE_COLUMNS,
    TARGET_COLUMN,
    generate_synthetic_cohort,
    introduce_mar_missingness,
)
from epi_ml_benchmark.imputation import ImputationScore, benchmark_imputers
from epi_ml_benchmark.modeling import (
    ModelScore,
    benchmark_models,
    compute_brier_skill_score,
    compute_calibration_slope_intercept,
    compute_expected_calibration_error,
    compute_maximum_calibration_error,
)
from epi_ml_benchmark.run_experiment import (
    main,
    run_all,
    write_imputation_scores_csv,
    write_model_scores_csv,
)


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


def test_maximum_calibration_error_and_input_validation() -> None:
    y_true_perfect = np.array([0, 0, 1, 1, 0, 1, 0, 1], dtype=float)
    y_prob_perfect = np.array([0.0, 0.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.5], dtype=float)
    assert compute_maximum_calibration_error(y_true_perfect, y_prob_perfect, n_bins=5) == 0.0

    # 8 well-calibrated samples in bin [0.0, 0.1], 2 badly miscalibrated samples in bin (0.8, 0.9]
    y_true_tail = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=float)
    y_prob_tail = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.9, 0.9], dtype=float)
    ece_tail = compute_expected_calibration_error(y_true_tail, y_prob_tail, n_bins=10)
    mce_tail = compute_maximum_calibration_error(y_true_tail, y_prob_tail, n_bins=10)
    assert np.isclose(ece_tail, 0.18)
    assert np.isclose(mce_tail, 0.9)
    assert mce_tail > ece_tail

    with pytest.raises(ValueError, match="n_bins"):
        compute_maximum_calibration_error(np.array([0, 1]), np.array([0.1, 0.9]), n_bins=0)

    with pytest.raises(ValueError, match="n_bins"):
        compute_maximum_calibration_error(np.array([0, 1]), np.array([0.1, 0.9]), n_bins=True)

    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        compute_maximum_calibration_error(np.array([0, 1]), np.array([0.2, 1.1]))


def test_brier_skill_score_and_input_validation() -> None:
    y_true = np.array([0, 0, 0, 1], dtype=float)
    assert np.isclose(
        compute_brier_skill_score(y_true, np.array([0.0, 0.0, 0.0, 1.0])),
        1.0,
    )
    assert np.isclose(
        compute_brier_skill_score(y_true, np.full(4, 0.25)),
        0.0,
    )
    assert compute_brier_skill_score(y_true, np.array([0.9, 0.9, 0.9, 0.1])) < 0.0

    with pytest.raises(ValueError, match="both binary classes"):
        compute_brier_skill_score(np.array([0, 0, 0]), np.array([0.1, 0.2, 0.3]))

    with pytest.raises(ValueError, match="same length"):
        compute_brier_skill_score(np.array([0, 1]), np.array([0.5]))

    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        compute_brier_skill_score(np.array([0, 1]), np.array([-0.1, 0.9]))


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
    assert 0.0 < scores[0].brier_skill_score < 1.0
    assert 0.0 <= scores[0].ece < 0.25
    assert 0.0 <= scores[0].mce <= 1.0
    assert scores[0].mce >= scores[0].ece
    assert abs(scores[0].calibration_intercept) < 0.5
    assert 0.5 < scores[0].calibration_slope < 1.5
    assert len(roc_data) == 3
    assert len(calibration_data) == 3
    assert "hba1c" in importance


def test_end_to_end_experiment_creates_artifacts(tmp_path: Path) -> None:
    payload = run_all(output_dir=tmp_path, n_samples=400, missing_rate=0.15, seed=42)
    assert payload["n_samples"] == 400
    assert (tmp_path / "metrics.json").exists()
    assert (tmp_path / "imputation_scores.csv").exists()
    assert (tmp_path / "model_scores.csv").exists()
    assert (tmp_path / "imputation_rmse.png").exists()
    assert (tmp_path / "roc_curves.png").exists()
    assert (tmp_path / "calibration_curve.png").exists()
    assert (tmp_path / "feature_importance.png").exists()

    with (tmp_path / "imputation_scores.csv").open(encoding="utf-8", newline="") as handle:
        imp_rows = list(csv.DictReader(handle))
    assert len(imp_rows) == 3

    with (tmp_path / "model_scores.csv").open(encoding="utf-8", newline="") as handle:
        model_rows = list(csv.DictReader(handle))
    assert len(model_rows) == 3


def test_cohort_and_missingness_input_validation_and_edge_cases() -> None:
    with pytest.raises(ValueError, match="positive integer"):
        generate_synthetic_cohort(n_samples=0)

    with pytest.raises(ValueError, match="positive integer"):
        generate_synthetic_cohort(n_samples=True)

    df = generate_synthetic_cohort(n_samples=20, seed=7)

    with pytest.raises(ValueError, match="not be empty"):
        introduce_mar_missingness(df.iloc[0:0], missing_rate=0.15)

    with pytest.raises(ValueError, match="required columns"):
        introduce_mar_missingness(df.drop(columns=["hba1c"]), missing_rate=0.15)

    with pytest.raises(ValueError, match="between 0.0 and 1.0"):
        introduce_mar_missingness(df, missing_rate=-0.05)

    with pytest.raises(ValueError, match="between 0.0 and 1.0"):
        introduce_mar_missingness(df, missing_rate=1.2)

    zero_masked, zero_flags = introduce_mar_missingness(df, missing_rate=0.0, seed=7)
    assert int(zero_flags.to_numpy().sum()) == 0
    assert int(zero_masked[IMPUTE_COLUMNS].isna().to_numpy().sum()) == 0

    full_masked, full_flags = introduce_mar_missingness(df, missing_rate=1.0, seed=7)
    assert bool(full_flags.to_numpy().all())
    assert bool(full_masked[IMPUTE_COLUMNS].isna().to_numpy().all())

    const_age_df = df.copy()
    const_age_df["age"] = 50.0
    const_masked, const_flags = introduce_mar_missingness(const_age_df, missing_rate=0.3, seed=7)
    assert int(const_flags.to_numpy().sum()) > 0
    assert int(const_masked[IMPUTE_COLUMNS].isna().to_numpy().sum()) == int(
        const_flags.to_numpy().sum()
    )


def test_benchmark_imputers_edge_cases() -> None:
    df = generate_synthetic_cohort(n_samples=120, seed=42)
    _, zero_flags = introduce_mar_missingness(df, missing_rate=0.0, seed=42)

    with pytest.raises(ValueError, match="at least one missing entry"):
        benchmark_imputers(df, df, zero_flags, seed=42)

    with pytest.raises(ValueError, match="must not be empty"):
        benchmark_imputers(df.iloc[0:0], df.iloc[0:0], zero_flags.iloc[0:0], seed=42)

    with pytest.raises(ValueError, match="required columns"):
        benchmark_imputers(df.drop(columns=["hba1c"]), df, zero_flags, seed=42)

    with pytest.raises(ValueError, match="identical indices"):
        benchmark_imputers(df, df.reset_index(drop=True).iloc[:-1], zero_flags, seed=42)

    dirty_true = df.copy()
    dirty_true.loc[dirty_true.index[0], "bmi"] = np.nan
    with pytest.raises(ValueError, match="must not contain missing values"):
        benchmark_imputers(dirty_true, df, zero_flags, seed=42)

    # Single column masked while other IMPUTE_COLUMNS have zero missing entries
    single_col_masked = df.copy()
    single_col_flags = zero_flags.copy()
    single_col_flags.iloc[:15, single_col_flags.columns.get_loc("hba1c")] = True
    single_col_masked.loc[single_col_flags["hba1c"], "hba1c"] = np.nan

    scores, _ = benchmark_imputers(df, single_col_masked, single_col_flags, seed=42)
    assert len(scores) == 3
    for score in scores:
        assert score.per_column_rmse["bmi"] == 0.0
        assert score.per_column_rmse["hba1c"] > 0.0

    # 100% missingness (all-NaN imputed columns) should complete cleanly without dropping features
    all_masked, all_flags = introduce_mar_missingness(df, missing_rate=1.0, seed=42)
    all_scores, all_imputed = benchmark_imputers(df, all_masked, all_flags, seed=42)
    assert len(all_scores) == 3
    for score in all_scores:
        assert np.isfinite(score.overall_rmse)
        assert np.isfinite(score.overall_mae)
        imputed_df = all_imputed[score.method]
        assert list(imputed_df.columns) == list(df.columns)
        assert not imputed_df[IMPUTE_COLUMNS].isna().any().any()


def test_benchmark_models_input_validation() -> None:
    df = generate_synthetic_cohort(n_samples=60, seed=7)

    with pytest.raises(ValueError, match="integer >= 2"):
        benchmark_models(df, n_splits=1, seed=7)

    with pytest.raises(ValueError, match="integer >= 2"):
        benchmark_models(df, n_splits=True, seed=7)

    with pytest.raises(ValueError, match="must not be empty"):
        benchmark_models(df.iloc[0:0], n_splits=2, seed=7)

    with pytest.raises(ValueError, match="required columns"):
        benchmark_models(df.drop(columns=["hba1c"]), n_splits=2, seed=7)

    masked, _ = introduce_mar_missingness(df, missing_rate=0.2, seed=7)
    with pytest.raises(ValueError, match="must not contain missing values"):
        benchmark_models(masked, n_splits=2, seed=7)

    single_class = df.copy()
    single_class[TARGET_COLUMN] = 0
    with pytest.raises(ValueError, match="both binary classes"):
        benchmark_models(single_class, n_splits=2, seed=7)

    minority_count = int(min((df[TARGET_COLUMN] == 0).sum(), (df[TARGET_COLUMN] == 1).sum()))
    with pytest.raises(ValueError, match="minority class count"):
        benchmark_models(df, n_splits=minority_count + 1, seed=7)


def test_write_benchmark_csv_exports(tmp_path: Path) -> None:
    imp_scores = [
        ImputationScore(
            method="MICE (Iterative)",
            overall_rmse=0.7518,
            overall_mae=0.5976,
            per_column_rmse={"bmi": 0.7504, "sbp": 0.7994, "hba1c": 0.7087, "fpg": 0.7424},
        ),
        ImputationScore(
            method="Median",
            overall_rmse=0.9964,
            overall_mae=0.8014,
            per_column_rmse={"bmi": 0.9652, "sbp": 1.0291},
        ),
    ]
    imp_csv = write_imputation_scores_csv(imp_scores, tmp_path / "nested" / "imputation_scores.csv")
    with imp_csv.open(encoding="utf-8", newline="") as handle:
        imp_reader = csv.DictReader(handle)
        assert imp_reader.fieldnames == [
            "method",
            "overall_rmse",
            "overall_mae",
            "bmi_rmse",
            "sbp_rmse",
            "hba1c_rmse",
            "fpg_rmse",
        ]
        imp_rows = list(imp_reader)
    assert len(imp_rows) == 2
    assert imp_rows[0]["method"] == "MICE (Iterative)"
    assert imp_rows[0]["hba1c_rmse"] == "0.7087"
    assert imp_rows[1]["fpg_rmse"] == ""

    model_scores = [
        ModelScore(
            model_name="Logistic Regression",
            roc_auc=0.8575,
            pr_auc=0.4767,
            brier_score=0.0739,
            brier_skill_score=0.2452,
            ece=0.0131,
            mce=0.0684,
            calibration_intercept=-0.054,
            calibration_slope=0.9609,
        )
    ]
    model_csv = write_model_scores_csv(model_scores, tmp_path / "model_scores.csv")
    with model_csv.open(encoding="utf-8", newline="") as handle:
        model_reader = csv.DictReader(handle)
        assert model_reader.fieldnames == [
            "model_name",
            "roc_auc",
            "pr_auc",
            "brier_score",
            "brier_skill_score",
            "ece",
            "mce",
            "calibration_intercept",
            "calibration_slope",
        ]
        model_rows = list(model_reader)
    assert len(model_rows) == 1
    assert model_rows[0]["model_name"] == "Logistic Regression"
    assert model_rows[0]["roc_auc"] == "0.8575"

    empty_csv = write_model_scores_csv([], tmp_path / "empty_model_scores.csv")
    with empty_csv.open(encoding="utf-8", newline="") as handle:
        empty_reader = csv.DictReader(handle)
        assert empty_reader.fieldnames == model_reader.fieldnames
        assert list(empty_reader) == []


def test_cli_no_csv_flag(tmp_path: Path) -> None:
    exit_code = main(
        [
            "--output-dir",
            str(tmp_path),
            "--n-samples",
            "120",
            "--missing-rate",
            "0.2",
            "--seed",
            "42",
            "--no-csv",
        ]
    )
    assert exit_code == 0
    assert (tmp_path / "metrics.json").exists()
    assert not (tmp_path / "imputation_scores.csv").exists()
    assert not (tmp_path / "model_scores.csv").exists()
