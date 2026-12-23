"""Missing-data imputation benchmark (Median vs KNN vs Iterative/MICE)."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.preprocessing import StandardScaler

from epi_ml_benchmark.data import FEATURE_COLUMNS, IMPUTE_COLUMNS


@dataclass(frozen=True)
class ImputationScore:
    """Imputation accuracy metrics on standardized masked values."""

    method: str
    overall_rmse: float
    overall_mae: float
    per_column_rmse: dict[str, float]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _validate_imputation_inputs(
    true_df: pd.DataFrame,
    masked_df: pd.DataFrame,
    mask_flags: pd.DataFrame,
) -> None:
    """Validate shapes, columns, indices, and missingness flags before imputation."""
    if true_df.empty or masked_df.empty or mask_flags.empty:
        raise ValueError("true_df, masked_df, and mask_flags must not be empty.")

    for name, frame, required in (
        ("true_df", true_df, FEATURE_COLUMNS),
        ("masked_df", masked_df, FEATURE_COLUMNS),
        ("mask_flags", mask_flags, IMPUTE_COLUMNS),
    ):
        missing_cols = sorted(set(required) - set(frame.columns))
        if missing_cols:
            raise ValueError(f"{name} is missing required columns: {', '.join(missing_cols)}")

    if not (true_df.index.equals(masked_df.index) and true_df.index.equals(mask_flags.index)):
        raise ValueError("true_df, masked_df, and mask_flags must share identical indices.")

    if true_df[FEATURE_COLUMNS].isna().any().any():
        raise ValueError("true_df must not contain missing values in feature columns.")

    if not any(bool(mask_flags[col].any()) for col in IMPUTE_COLUMNS):
        raise ValueError(
            "mask_flags must contain at least one missing entry to evaluate imputation."
        )


def benchmark_imputers(
    true_df: pd.DataFrame,
    masked_df: pd.DataFrame,
    mask_flags: pd.DataFrame,
    seed: int = 42,
) -> tuple[list[ImputationScore], dict[str, pd.DataFrame]]:
    """Evaluate Median, KNN, and MICE (IterativeImputer) on MAR-masked clinical columns."""
    _validate_imputation_inputs(true_df, masked_df, mask_flags)

    scaler = StandardScaler()
    true_features = true_df[FEATURE_COLUMNS].copy()
    masked_features = masked_df[FEATURE_COLUMNS].copy()

    # Fit scaler on ground truth solely to compute scale-invariant RMSE/MAE across units.
    scaler.fit(true_features)
    true_scaled = pd.DataFrame(
        scaler.transform(true_features),
        columns=FEATURE_COLUMNS,
        index=true_df.index,
    )

    imputers = {
        "Median": SimpleImputer(strategy="median", keep_empty_features=True),
        "KNN (k=7)": KNNImputer(n_neighbors=7, weights="distance", keep_empty_features=True),
        "MICE (Iterative)": IterativeImputer(
            max_iter=15, random_state=seed, keep_empty_features=True
        ),
    }

    scores: list[ImputationScore] = []
    imputed_datasets: dict[str, pd.DataFrame] = {}

    # Compute column statistics once; fall back safely when a column is all-NaN or single-valued.
    col_means = masked_features.mean().fillna(0.0)
    col_stds = masked_features.std().replace(0, 1.0).fillna(1.0)
    standardized_masked = (masked_features - col_means) / col_stds

    for name, imputer in imputers.items():
        # Standardize before distance/regression-based imputation, then inverse-transform.
        imputed_std = pd.DataFrame(
            imputer.fit_transform(standardized_masked),
            columns=FEATURE_COLUMNS,
            index=true_df.index,
        )
        imputed_raw = imputed_std * col_stds + col_means

        imputed_full = true_df.copy()
        imputed_full[FEATURE_COLUMNS] = imputed_raw
        imputed_datasets[name] = imputed_full

        imputed_scaled = pd.DataFrame(
            scaler.transform(imputed_raw),
            columns=FEATURE_COLUMNS,
            index=true_df.index,
        )

        all_true: list[np.ndarray] = []
        all_pred: list[np.ndarray] = []
        per_col_rmse: dict[str, float] = {}

        for col in IMPUTE_COLUMNS:
            idx = mask_flags[col].to_numpy()
            if not np.any(idx):
                per_col_rmse[col] = 0.0
                continue
            y_true_col = true_scaled.loc[idx, col].to_numpy()
            y_pred_col = imputed_scaled.loc[idx, col].to_numpy()
            per_col_rmse[col] = round(float(root_mean_squared_error(y_true_col, y_pred_col)), 4)
            all_true.append(y_true_col)
            all_pred.append(y_pred_col)

        stacked_true = np.concatenate(all_true)
        stacked_pred = np.concatenate(all_pred)
        scores.append(
            ImputationScore(
                method=name,
                overall_rmse=round(float(root_mean_squared_error(stacked_true, stacked_pred)), 4),
                overall_mae=round(float(mean_absolute_error(stacked_true, stacked_pred)), 4),
                per_column_rmse=per_col_rmse,
            )
        )

    scores.sort(key=lambda item: item.overall_rmse)
    return scores, imputed_datasets
