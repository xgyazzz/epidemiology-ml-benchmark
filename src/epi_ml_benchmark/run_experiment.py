"""CLI entrypoint to run the epidemiology ML benchmark and export plots/metrics."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import fields
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from epi_ml_benchmark.data import (
    IMPUTE_COLUMNS,
    TARGET_COLUMN,
    generate_synthetic_cohort,
    introduce_mar_missingness,
)
from epi_ml_benchmark.imputation import ImputationScore, benchmark_imputers
from epi_ml_benchmark.modeling import ModelScore, benchmark_models


def _plot_imputation(
    scores: list[ImputationScore],
    out_path: Path,
    n_samples: int = 2000,
    missing_rate: float = 0.15,
) -> None:
    methods = [s.method for s in scores]
    rmses = [s.overall_rmse for s in scores]

    fig, ax = plt.subplots(figsize=(7, 4.2))
    colors = ["#2563eb", "#0ea5e9", "#94a3b8"][: len(methods)]
    bars = ax.bar(methods, rmses, color=colors, width=0.55)
    ax.set_ylabel("Standardized RMSE (lower is better)")
    ax.set_title(
        f"MAR Missing-Data Imputation Accuracy (n={n_samples:,}, {missing_rate * 100:g}% missing)"
    )
    ax.set_ylim(0, max(rmses) * 1.2)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, val in zip(bars, rmses, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.015,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_roc(
    roc_data: dict[str, tuple[np.ndarray, np.ndarray, float]], out_path: Path
) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    for name, (fpr, tpr, auc_val) in roc_data.items():
        ax.plot(fpr, tpr, linewidth=2.0, label=f"{name} (AUC = {auc_val:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="#94a3b8", linewidth=1.2, label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("5-Year T2DM Risk Prediction: 5-Fold CV ROC Curves")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_calibration(
    calibration_data: dict[str, tuple[np.ndarray, np.ndarray, float]], out_path: Path
) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    for name, (prob_pred, prob_true, ece_val) in calibration_data.items():
        ax.plot(
            prob_pred,
            prob_true,
            marker="o",
            linewidth=2.0,
            label=f"{name} (ECE = {ece_val:.4f})",
        )
    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="#94a3b8",
        linewidth=1.2,
        label="Perfectly calibrated",
    )
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed 5-Year T2DM Event Rate")
    ax.set_title("5-Year T2DM Risk Prediction: Calibration Curves (10 Quantile Bins)")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_importance(importance: dict[str, float], best_model: str, out_path: Path) -> None:
    labels = list(importance.keys())[::-1]
    values = [importance[k] for k in labels]

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.barh(labels, values, color="#1d4ed8", height=0.6)
    ax.set_xlabel("Mean ROC-AUC Decrease (Permutation Importance)")
    ax.set_title(f"Top Predictors ({best_model})")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _write_csv_rows(
    rows: list[dict[str, object]],
    fieldnames: list[str],
    out_path: Path,
) -> Path:
    """Write tabular benchmark rows to a UTF-8 CSV file with an explicit header."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return out_path


def write_imputation_scores_csv(scores: list[ImputationScore], out_path: Path) -> Path:
    """Export imputation benchmark metrics with flattened per-column RMSE columns."""
    per_col_fields = [f"{col}_rmse" for col in IMPUTE_COLUMNS]
    fieldnames = ["method", "overall_rmse", "overall_mae", *per_col_fields]
    rows: list[dict[str, object]] = []
    for score in scores:
        row: dict[str, object] = {
            "method": score.method,
            "overall_rmse": score.overall_rmse,
            "overall_mae": score.overall_mae,
        }
        for col in IMPUTE_COLUMNS:
            row[f"{col}_rmse"] = score.per_column_rmse.get(col, "")
        rows.append(row)
    return _write_csv_rows(rows, fieldnames, out_path)


def write_model_scores_csv(scores: list[ModelScore], out_path: Path) -> Path:
    """Export cross-validated model discrimination and calibration metrics to CSV."""
    fieldnames = [field.name for field in fields(ModelScore)]
    rows = [score.to_dict() for score in scores]
    return _write_csv_rows(rows, fieldnames, out_path)


def run_all(
    output_dir: Path,
    n_samples: int = 2000,
    missing_rate: float = 0.15,
    seed: int = 42,
    export_csv: bool = True,
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)

    cohort = generate_synthetic_cohort(n_samples=n_samples, seed=seed)
    masked, mask_flags = introduce_mar_missingness(
        cohort, missing_rate=missing_rate, seed=seed
    )

    imputation_scores, imputed_datasets = benchmark_imputers(
        cohort, masked, mask_flags, seed=seed
    )
    best_imputer_name = imputation_scores[0].method
    best_imputed_df = imputed_datasets[best_imputer_name]

    model_scores, roc_data, calibration_data, importance = benchmark_models(
        best_imputed_df, n_splits=5, seed=seed
    )

    _plot_imputation(
        imputation_scores,
        output_dir / "imputation_rmse.png",
        n_samples=n_samples,
        missing_rate=missing_rate,
    )
    _plot_roc(roc_data, output_dir / "roc_curves.png")
    _plot_calibration(calibration_data, output_dir / "calibration_curve.png")
    _plot_importance(importance, model_scores[0].model_name, output_dir / "feature_importance.png")

    if export_csv:
        write_imputation_scores_csv(imputation_scores, output_dir / "imputation_scores.csv")
        write_model_scores_csv(model_scores, output_dir / "model_scores.csv")

    incidence_rate = round(float(cohort[TARGET_COLUMN].mean()), 4)
    payload: dict[str, object] = {
        "n_samples": n_samples,
        "missing_rate": missing_rate,
        "t2dm_5yr_incidence": incidence_rate,
        "best_imputer": best_imputer_name,
        "imputation_scores": [s.to_dict() for s in imputation_scores],
        "model_scores": [m.to_dict() for m in model_scores],
        "feature_importance": importance,
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="epi-benchmark",
        description="Run synthetic epidemiology imputation and risk prediction benchmark.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--n-samples", type=int, default=2000)
    parser.add_argument("--missing-rate", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--no-csv",
        action="store_true",
        help="Skip writing imputation_scores.csv and model_scores.csv.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    payload = run_all(
        output_dir=args.output_dir,
        n_samples=args.n_samples,
        missing_rate=args.missing_rate,
        seed=args.seed,
        export_csv=not args.no_csv,
    )
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
