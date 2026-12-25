# epidemiology-ml-benchmark

[![CI](https://github.com/xgyazzz/epidemiology-ml-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/xgyazzz/epidemiology-ml-benchmark/actions/workflows/ci.yml)

[日本語](#日本語) | [English](#english)

---

## 日本語

**100%合成の前向きコホートデータ**（`n = 2,000`）を用いて、欠損値補完手法と5年以内の2型糖尿病（T2DM）発症リスク予測モデルを比較検証する、再現可能な **疫学・機械学習ベンチマーク** です。

> **データプライバシーに関する注記**: 本リポジトリのすべてのデータセットはプログラムにより合成生成されています（`src/epi_ml_benchmark/data.py`）。実際の患者データ・臨床データ・大学研究コホートの記録は一切使用・保存していません。

### 研究の背景と問い

疫学コホート研究の実務では、次の2点が頻繁に課題となります。
1. **MAR欠損データの補完**: 健診バイオマーカー（`HbA1c`, `FPG`, `SBP`, `BMI` など）には Missing-At-Random（MAR）欠損が生じやすく、単純な **中央値（Median）補完** と比べて多変量補完（**MICE / KNN**）でどの程度精度が改善するのか。
2. **古典的統計モデル vs. 機械学習モデル**: 中規模・低次元の臨床テーブルデータ（`n = 2,000`、ベースライン説明変数10個）において、決定木系MLモデル（**Random Forest**, **HistGradientBoosting**）は、判別能（**ROC-AUC / PR-AUC**）および確率の較正性能（**Brier Score / BSS / ECE / MCE / Calibration Intercept & Slope**）で **ロジスティック回帰（Logistic Regression）** を上回るのか。

### ベンチマーク結果（`n = 2,000`、MAR欠損率 15%、5年発症率 = 11.0%）

#### 1. 欠損値補完の精度（標準化スケール）

| 手法 | 全体 RMSE (↓) | 全体 MAE (↓) | `hba1c` RMSE | `fpg` RMSE | `bmi` RMSE | `sbp` RMSE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **MICE (Iterative)** | **0.7518** | **0.5976** | 0.7087 | 0.7424 | 0.7504 | 0.7994 |
| KNN (k=7) | 0.8707 | 0.6879 | 0.8197 | 0.8661 | 0.8949 | 0.8971 |
| Median | 0.9964 | 0.8014 | 0.9911 | 0.9975 | 0.9652 | 1.0291 |

![Imputation RMSE Comparison](results/imputation_rmse.png)

#### 2. 5年T2DM発症リスク予測（MICE補完データに対する5分割層化交差検証）

| モデル | ROC-AUC (↑) | PR-AUC (↑) | Brier Score (↓) | BSS (↑) | ECE (↓) | MCE (↓) | Cal. Intercept (→0) | Cal. Slope (→1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **0.8575** | **0.4767** | **0.0739** | **0.2455** | **0.0131** | 0.6031 | -0.0540 | 0.9609 |
| Random Forest | 0.8394 | 0.4511 | 0.0763 | 0.2208 | 0.0142 | **0.1749** | **-0.0416** | **0.9784** |
| HistGradientBoosting | 0.8352 | 0.4280 | 0.0785 | 0.1977 | 0.0227 | 0.9043 | -0.2842 | 0.7605 |

![ROC Curves](results/roc_curves.png)

![Calibration Curves](results/calibration_curve.png)

#### 3. 主要な予測因子（Permutation Importance）

![Feature Importance](results/feature_importance.png)

#### 疫学的な考察・ポイント
- **多変量補完の有効性**: バイオマーカー間の相関（`HbA1c`–`FPG`–`BMI`）を活用することで、**MICE** は中央値補完と比較して標準化RMSEを **24.5%** 低減しました（`0.7518` vs `0.9964`）。
- **低次元コホートにおける古典的ベースラインの強さ**: データ生成過程に非線形交互作用を含めても、`n = 2,000` の規模では正則化 **ロジスティック回帰** が最高の ROC-AUC（`0.8575`）と最良の Brier / BSS / ECE（`Brier = 0.0739`, `BSS = 0.2455`, `ECE = 0.0131`, `Slope = 0.9609`）を達成しました。一方、`HistGradientBoosting` は `Calibration Slope = 0.7605`・`MCE = 0.9043` と高リスク側で過信傾向を示しており、臨床疫学において古典的統計モデルが依然として不可欠なベースラインであることを示しています。

### クイックスタート

#### ローカル Python 環境
```bash
pip install -e ".[dev]"
pytest -v
epi-benchmark --output-dir results --n-samples 2000 --missing-rate 0.15 --seed 42
```

実行すると、`results/` 配下に4種類の可視化PNG画像、`metrics.json`、および集計表CSV（`imputation_scores.csv` / `model_scores.csv`）が出力されます（CSV出力を省く場合は `--no-csv` を指定してください）。

#### Docker で実行
```bash
docker build -t epidemiology-ml-benchmark .
docker run --rm epidemiology-ml-benchmark
```

### ライセンス
MIT

---

## English

A reproducible **epidemiology & machine learning benchmark** evaluating missing-data imputation strategies and 5-year Type 2 Diabetes Mellitus (T2DM) risk prediction models on a **100% synthetic prospective cohort** (`n = 2,000`).

> **Data Privacy Notice**: All datasets in this repository are synthetically generated (`src/epi_ml_benchmark/data.py`). No real patient, clinical, or university research cohort records are used or stored.

### Research Motivation

In epidemiological cohort studies, two practical questions frequently arise:
1. **Missing Data (MAR)**: Health checkup biomarkers (e.g., `HbA1c`, `FPG`, `SBP`, `BMI`) often have Missing-At-Random (MAR) patterns. How much accuracy is gained by multivariate imputation (**MICE / KNN**) compared to naive **Median** imputation?
2. **Classical Statistics vs. Machine Learning**: On moderate-sized, low-dimensional clinical tables (`n = 2,000`, 10 baseline predictors), do tree-based ML models (**Random Forest**, **HistGradientBoosting**) outperform **Logistic Regression** in discrimination (**ROC-AUC / PR-AUC**) and probability calibration (**Brier Score / BSS / ECE / MCE / Calibration Intercept & Slope**)?

### Benchmark Results (`n = 2,000`, 15% MAR Missingness, 5-Year Incidence = 11.0%)

#### 1. Missing-Data Imputation Accuracy (Standardized Scale)

| Method | Overall RMSE (↓) | Overall MAE (↓) | `hba1c` RMSE | `fpg` RMSE | `bmi` RMSE | `sbp` RMSE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **MICE (Iterative)** | **0.7518** | **0.5976** | 0.7087 | 0.7424 | 0.7504 | 0.7994 |
| KNN (k=7) | 0.8707 | 0.6879 | 0.8197 | 0.8661 | 0.8949 | 0.8971 |
| Median | 0.9964 | 0.8014 | 0.9911 | 0.9975 | 0.9652 | 1.0291 |

![Imputation RMSE Comparison](results/imputation_rmse.png)

#### 2. 5-Year T2DM Risk Prediction (5-Fold Stratified CV on MICE-Imputed Cohort)

| Model | ROC-AUC (↑) | PR-AUC (↑) | Brier Score (↓) | BSS (↑) | ECE (↓) | MCE (↓) | Cal. Intercept (→0) | Cal. Slope (→1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **0.8575** | **0.4767** | **0.0739** | **0.2455** | **0.0131** | 0.6031 | -0.0540 | 0.9609 |
| Random Forest | 0.8394 | 0.4511 | 0.0763 | 0.2208 | 0.0142 | **0.1749** | **-0.0416** | **0.9784** |
| HistGradientBoosting | 0.8352 | 0.4280 | 0.0785 | 0.1977 | 0.0227 | 0.9043 | -0.2842 | 0.7605 |

![ROC Curves](results/roc_curves.png)

![Calibration Curves](results/calibration_curve.png)

#### 3. Top Predictors (Permutation Importance)

![Feature Importance](results/feature_importance.png)

#### Key Epidemiological Takeaways
- **Multivariate imputation matters**: **MICE** reduced standardized imputation RMSE by **24.5%** compared to Median imputation (`0.7518` vs `0.9964`) by leveraging inter-biomarker correlations (`HbA1c`–`FPG`–`BMI`).
- **Simple baselines remain strong on low-dimensional cohorts**: Even with nonlinear interaction terms in the data-generating process, regularized **Logistic Regression** achieved the highest ROC-AUC (`0.8575`) and best Brier / BSS / ECE (`Brier = 0.0739`, `BSS = 0.2455`, `ECE = 0.0131`, `Slope = 0.9609`) at `n = 2,000`, whereas `HistGradientBoosting` showed mild overconfidence (`Calibration Slope = 0.7605`, `MCE = 0.9043`), illustrating why classical statistical models remain essential benchmarks in clinical epidemiology.

### Quick Start

#### Local Python
```bash
pip install -e ".[dev]"
pytest -v
epi-benchmark --output-dir results --n-samples 2000 --missing-rate 0.15 --seed 42
```

This generates four diagnostic PNG plots, `metrics.json`, and summary CSV tables (`imputation_scores.csv`, `model_scores.csv`) in the output directory (pass `--no-csv` to skip CSV export).

#### Docker
```bash
docker build -t epidemiology-ml-benchmark .
docker run --rm epidemiology-ml-benchmark
```

### License
MIT
