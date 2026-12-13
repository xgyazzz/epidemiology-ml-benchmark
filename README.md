# epidemiology-ml-benchmark

[![CI](https://github.com/xgyazzz/epidemiology-ml-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/xgyazzz/epidemiology-ml-benchmark/actions/workflows/ci.yml)

A reproducible **epidemiology & machine learning benchmark** evaluating missing-data imputation strategies and 5-year Type 2 Diabetes Mellitus (T2DM) risk prediction models on a **100% synthetic prospective cohort** (`n = 2,000`).

> **Data Privacy Notice**: All datasets in this repository are synthetically generated (`src/epi_ml_benchmark/data.py`). No real patient, clinical, or university research cohort records are used or stored.

## Research Motivation

In epidemiological cohort studies, two practical questions frequently arise:
1. **Missing Data (MAR)**: Health checkup biomarkers (e.g., `HbA1c`, `FPG`, `SBP`, `BMI`) often have Missing-At-Random (MAR) patterns. How much accuracy is gained by multivariate imputation (**MICE / KNN**) compared to naive **Median** imputation?
2. **Classical Statistics vs. Machine Learning**: On moderate-sized, low-dimensional clinical tables (`n = 2,000`, 10 baseline predictors), do tree-based ML models (**Random Forest**, **HistGradientBoosting**) outperform **Logistic Regression** in discrimination (**ROC-AUC / PR-AUC**) and probability calibration (**Brier Score / Expected Calibration Error (ECE)**)?

## Benchmark Results (`n = 2,000`, 15% MAR Missingness, 5-Year Incidence = 11.0%)

### 1. Missing-Data Imputation Accuracy (Standardized Scale)

| Method | Overall RMSE (↓) | Overall MAE (↓) | `hba1c` RMSE | `fpg` RMSE | `bmi` RMSE | `sbp` RMSE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **MICE (Iterative)** | **0.7518** | **0.5976** | 0.7087 | 0.7424 | 0.7504 | 0.7994 |
| KNN (k=7) | 0.8707 | 0.6879 | 0.8197 | 0.8661 | 0.8949 | 0.8971 |
| Median | 0.9964 | 0.8014 | 0.9911 | 0.9975 | 0.9652 | 1.0291 |

![Imputation RMSE Comparison](results/imputation_rmse.png)

### 2. 5-Year T2DM Risk Prediction (5-Fold Stratified CV on MICE-Imputed Cohort)

| Model | ROC-AUC (↑) | PR-AUC (↑) | Brier Score (↓) | ECE (↓) |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **0.8575** | **0.4767** | **0.0739** | **0.0131** |
| Random Forest | 0.8394 | 0.4511 | 0.0763 | 0.0142 |
| HistGradientBoosting | 0.8352 | 0.4280 | 0.0785 | 0.0227 |

![ROC Curves](results/roc_curves.png)

![Calibration Curves](results/calibration_curve.png)

### 3. Top Predictors (Permutation Importance)

![Feature Importance](results/feature_importance.png)

### Key Epidemiological Takeaways
- **Multivariate imputation matters**: **MICE** reduced standardized imputation RMSE by **24.5%** compared to Median imputation (`0.7518` vs `0.9964`) by leveraging inter-biomarker correlations (`HbA1c`–`FPG`–`BMI`).
- **Simple baselines remain strong on low-dimensional cohorts**: Even with nonlinear interaction terms in the data-generating process, regularized **Logistic Regression** achieved the highest ROC-AUC (`0.8575`) and best probability calibration (`Brier = 0.0739`, `ECE = 0.0131`) at `n = 2,000`, illustrating why classical statistical models remain essential benchmarks in clinical epidemiology.

## Quick Start

### Local Python
```bash
pip install -e ".[dev]"
pytest -v
epi-benchmark --output-dir results --n-samples 2000 --missing-rate 0.15 --seed 42
```

### Docker
```bash
docker build -t epidemiology-ml-benchmark .
docker run --rm epidemiology-ml-benchmark
```

## License
MIT
