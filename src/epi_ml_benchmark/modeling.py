"""Risk prediction model benchmark comparing classical statistics and ML models."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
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

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def benchmark_models(
    df: pd.DataFrame,
    n_splits: int = 5,
    seed: int = 42,
) -> tuple[
    list[ModelScore],
    dict[str, tuple[np.ndarray, np.ndarray, float]],
    dict[str, float],
]:
    """Compare Logistic Regression, Random Forest, and HistGradientBoosting via CV."""
    x_data = df[FEATURE_COLUMNS]
    y_data = df[TARGET_COLUMN].to_numpy()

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

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    scores: list[ModelScore] = []
    roc_data: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}

    for name, estimator in models.items():
        oof_probs = np.zeros(len(df), dtype=float)
        for train_idx, val_idx in skf.split(x_data, y_data):
            estimator.fit(x_data.iloc[train_idx], y_data[train_idx])
            oof_probs[val_idx] = estimator.predict_proba(x_data.iloc[val_idx])[:, 1]

        roc_auc = float(roc_auc_score(y_data, oof_probs))
        pr_auc = float(average_precision_score(y_data, oof_probs))
        brier = float(brier_score_loss(y_data, oof_probs))

        scores.append(
            ModelScore(
                model_name=name,
                roc_auc=round(roc_auc, 4),
                pr_auc=round(pr_auc, 4),
                brier_score=round(brier, 4),
            )
        )
        fpr, tpr, _ = roc_curve(y_data, oof_probs)
        roc_data[name] = (fpr, tpr, roc_auc)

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

    return scores, roc_data, importance
