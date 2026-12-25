"""Risk prediction model benchmark comparing classical statistics and ML models."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from epi_ml_benchmark.data import FEATURE_COLUMNS, TARGET_COLUMN


@dataclass(frozen=True)
class ModelScore:
    """Cross-validated discrimination and calibration metrics."""

    model_name: str
    roc_auc: float
    pr_auc: float
    brier_score: float
    brier_skill_score: float
    ece: float
    mce: float
    calibration_intercept: float
    calibration_slope: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _validate_calibration_inputs(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate 1D binary targets and predicted probabilities in [0, 1]."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_prob_arr = np.asarray(y_prob, dtype=float)

    if y_true_arr.ndim != 1 or y_prob_arr.ndim != 1:
        raise ValueError("y_true and y_prob must be 1D arrays.")
    if len(y_true_arr) == 0 or len(y_true_arr) != len(y_prob_arr):
        raise ValueError("y_true and y_prob must be non-empty and have the same length.")
    if not (np.all(np.isfinite(y_true_arr)) and np.all(np.isfinite(y_prob_arr))):
        raise ValueError("y_true and y_prob must contain only finite values.")
    if np.any((y_prob_arr < 0.0) | (y_prob_arr > 1.0)):
        raise ValueError("y_prob values must lie within [0, 1].")

    return y_true_arr, y_prob_arr


def _compute_calibration_bin_errors(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> tuple[list[tuple[int, float]], int]:
    """Compute per-bin sample counts and absolute calibration gaps."""
    if isinstance(n_bins, bool) or not isinstance(n_bins, int | np.integer) or n_bins <= 0:
        raise ValueError("n_bins must be a positive integer.")

    y_true_arr, y_prob_arr = _validate_calibration_inputs(y_true, y_prob)

    n_bins_int = int(n_bins)
    bin_edges = np.linspace(0.0, 1.0, n_bins_int + 1)
    bin_errors: list[tuple[int, float]] = []

    for idx in range(n_bins_int):
        low, high = bin_edges[idx], bin_edges[idx + 1]
        if idx == 0:
            in_bin = (y_prob_arr >= low) & (y_prob_arr <= high)
        else:
            in_bin = (y_prob_arr > low) & (y_prob_arr <= high)

        bin_count = int(np.sum(in_bin))
        if bin_count == 0:
            continue

        avg_conf = float(np.mean(y_prob_arr[in_bin]))
        avg_acc = float(np.mean(y_true_arr[in_bin]))
        bin_errors.append((bin_count, abs(avg_acc - avg_conf)))

    return bin_errors, len(y_true_arr)


def compute_expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) over uniform probability bins."""
    bin_errors, n_total = _compute_calibration_bin_errors(y_true, y_prob, n_bins=n_bins)
    ece = sum((bin_count / n_total) * gap for bin_count, gap in bin_errors)
    return float(ece)


def compute_maximum_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute Maximum Calibration Error (MCE) across non-empty probability bins."""
    bin_errors, _ = _compute_calibration_bin_errors(y_true, y_prob, n_bins=n_bins)
    return float(max((gap for _, gap in bin_errors), default=0.0))


def compute_brier_skill_score(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> float:
    """Compute Brier Skill Score (BSS) relative to a prevalence-only baseline."""
    y_true_arr, y_prob_arr = _validate_calibration_inputs(y_true, y_prob)

    unique_targets = set(np.unique(y_true_arr).tolist())
    if unique_targets != {0.0, 1.0}:
        raise ValueError("y_true must contain both binary classes (0 and 1).")

    prevalence = float(np.mean(y_true_arr))
    ref_brier = prevalence * (1.0 - prevalence)
    brier = float(brier_score_loss(y_true_arr, y_prob_arr))
    return float(1.0 - (brier / ref_brier))


def compute_calibration_slope_intercept(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> tuple[float, float]:
    """Compute logistic calibration intercept and slope from predicted probabilities.

    Fits logit(P(y=1)) = intercept + slope * logit(y_prob).
    """
    y_true_arr, y_prob_arr = _validate_calibration_inputs(y_true, y_prob)

    unique_targets = set(np.unique(y_true_arr).tolist())
    if unique_targets != {0.0, 1.0}:
        raise ValueError("y_true must contain both binary classes (0 and 1).")

    clipped = np.clip(y_prob_arr, 1e-15, 1.0 - 1e-15)
    logit_p = np.log(clipped / (1.0 - clipped))
    if np.allclose(logit_p, logit_p[0]):
        raise ValueError("y_prob must have non-zero variance to estimate calibration slope.")

    # Solve exact unpenalized 2-parameter logistic MLE via Newton-Raphson (IRLS)
    # to avoid scikit-learn version-specific regularization parameter deprecations.
    design = np.column_stack([np.ones_like(logit_p), logit_p])
    beta = np.array([0.0, 1.0], dtype=float)
    for _ in range(50):
        eta = np.clip(design @ beta, -30.0, 30.0)
        p_hat = 1.0 / (1.0 + np.exp(-eta))
        grad = design.T @ (y_true_arr - p_hat)
        weights = np.maximum(p_hat * (1.0 - p_hat), 1e-12)
        hessian = (design * weights[:, None]).T @ design + 1e-12 * np.eye(2)
        step = np.linalg.solve(hessian, grad)
        beta = beta + step
        if float(np.max(np.abs(step))) < 1e-10:
            break

    return float(beta[0]), float(beta[1])


def benchmark_models(
    df: pd.DataFrame,
    n_splits: int = 5,
    seed: int = 42,
) -> tuple[
    list[ModelScore],
    dict[str, tuple[np.ndarray, np.ndarray, float]],
    dict[str, tuple[np.ndarray, np.ndarray, float]],
    dict[str, float],
]:
    """Compare Logistic Regression, Random Forest, and HistGradientBoosting via CV."""
    if isinstance(n_splits, bool) or not isinstance(n_splits, int | np.integer) or n_splits < 2:
        raise ValueError("n_splits must be an integer >= 2.")
    if df.empty:
        raise ValueError("df must not be empty.")

    required_cols = [*FEATURE_COLUMNS, TARGET_COLUMN]
    missing_cols = sorted(set(required_cols) - set(df.columns))
    if missing_cols:
        raise ValueError(f"df is missing required columns: {', '.join(missing_cols)}")

    x_data = df[FEATURE_COLUMNS]
    if x_data.isna().any().any():
        raise ValueError("Feature columns must not contain missing values before modeling.")

    y_data = df[TARGET_COLUMN].to_numpy()
    y_arr = np.asarray(y_data, dtype=float)
    if not np.all(np.isfinite(y_arr)) or set(np.unique(y_arr).tolist()) != {0.0, 1.0}:
        raise ValueError("Target column must contain both binary classes (0 and 1).")

    min_class_count = int(min(np.sum(y_arr == 0.0), np.sum(y_arr == 1.0)))
    n_splits_int = int(n_splits)
    if n_splits_int > min_class_count:
        raise ValueError(
            f"n_splits ({n_splits_int}) cannot exceed the minority class count ({min_class_count})."
        )

    models: dict[str, object] = {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
            ]
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            min_samples_leaf=10,
            random_state=seed,
            n_jobs=-1,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=150,
            max_depth=4,
            learning_rate=0.05,
            min_samples_leaf=25,
            random_state=seed,
        ),
    }

    skf = StratifiedKFold(n_splits=n_splits_int, shuffle=True, random_state=seed)
    scores: list[ModelScore] = []
    roc_data: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    calibration_data: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}

    for name, estimator in models.items():
        oof_probs = np.zeros(len(df), dtype=float)
        for train_idx, val_idx in skf.split(x_data, y_data):
            estimator.fit(x_data.iloc[train_idx], y_data[train_idx])
            oof_probs[val_idx] = estimator.predict_proba(x_data.iloc[val_idx])[:, 1]

        roc_auc = float(roc_auc_score(y_data, oof_probs))
        pr_auc = float(average_precision_score(y_data, oof_probs))
        brier = float(brier_score_loss(y_data, oof_probs))
        bss = compute_brier_skill_score(y_data, oof_probs)
        ece = compute_expected_calibration_error(y_data, oof_probs, n_bins=10)
        mce = compute_maximum_calibration_error(y_data, oof_probs, n_bins=10)
        cal_intercept, cal_slope = compute_calibration_slope_intercept(y_data, oof_probs)

        scores.append(
            ModelScore(
                model_name=name,
                roc_auc=round(roc_auc, 4),
                pr_auc=round(pr_auc, 4),
                brier_score=round(brier, 4),
                brier_skill_score=round(bss, 4),
                ece=round(ece, 4),
                mce=round(mce, 4),
                calibration_intercept=round(cal_intercept, 4),
                calibration_slope=round(cal_slope, 4),
            )
        )
        fpr, tpr, _ = roc_curve(y_data, oof_probs)
        roc_data[name] = (fpr, tpr, roc_auc)

        prob_true, prob_pred = calibration_curve(
            y_data, oof_probs, n_bins=10, strategy="quantile"
        )
        calibration_data[name] = (prob_pred, prob_true, ece)

    scores.sort(key=lambda item: item.roc_auc, reverse=True)

    # Compute permutation importance on the top-performing model.
    best_model_name = scores[0].model_name
    best_estimator = models[best_model_name]
    best_estimator.fit(x_data, y_data)
    perm = permutation_importance(
        best_estimator,
        x_data,
        y_data,
        scoring="roc_auc",
        n_repeats=10,
        random_state=seed,
        n_jobs=-1,
    )
    importance = {
        col: round(float(val), 4)
        for col, val in sorted(
            zip(FEATURE_COLUMNS, perm.importances_mean, strict=True),
            key=lambda kv: kv[1],
            reverse=True,
        )
    }

    return scores, roc_data, calibration_data, importance
