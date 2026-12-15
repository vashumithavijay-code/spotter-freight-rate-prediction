# Spotter Freight Rate Prediction

Reproducible end-to-end machine learning pipeline for Spotter freight-rate prediction (`posted_rate`) using chronological validation, leak-free feature engineering, and an outlier-robust **ExtraTrees + LightGBM (L1)** hybrid rate-per-mile ensemble.

## Key Engineering Highlights

1. **Data Quality & Leakage Safeguards**
   - **Negative Weights (`weight < 0`)**: Recovered 292 sign-flipped training records (0.61%) and 145 validation records (1.21%) via `abs(weight)` with explicit indicator flags and equipment-median imputation.
   - **Missing `market_index`**: Imputed missing records using same-date batch medians with a fallback seasonal/day-of-week `HistGradientBoostingRegressor` fitted exclusively on training folds.
   - **Non-Stationary `quote_signal` Trap**: Exploratory analysis revealed `quote_signal` flips correlation sign across months (`r ≈ -0.71` in Jan–Mar/Jun/Sep, `+0.72` in Apr–May/Jul/Oct, and pure noise `r ≈ 0.01` in Aug, Nov, and Dec). Excluding `quote_signal` improved August expanding-fold MAE from `$144.41` to `$82.66`.
   - **Extreme Rate Outliers**: ~1.4% of training records exhibit extreme synthetic rate-per-mile corruptions (`< $1.20/mi` or `> $3.80/mi`). Predicting `rate_per_mile` with winsorized training targets (`[1.20, 3.80]`) and L1-boosted + randomized-tree ensembles preserves accuracy on 98.5% inliers (`MAE = $63.38`, `R² = 0.9959`) while lowering overall holdout MAE and RMSE.
   - **Unseen Cities Generalization**: `validation.csv` introduces 8 cities absent from `train_test.csv` (~12.2% of validation routes). Modeling continuous coordinates, great-circle haversine distance, circuity, and directional bearings ensures seamless generalization.

2. **Chronological Validation Strategy**
   - **Primary Holdout**: Train on Jan 1 – Aug 31, 2025 (38,477 rows, 80.2%), evaluate on Sep 1 – Oct 31, 2025 (9,523 rows, 19.8%) to mirror the 2-month future horizon of `validation.csv` (Nov–Dec 2025).
   - **Expanding-Window CV**: 4 monthly expanding folds (`2025-07`, `2025-08`, `2025-09`, `2025-10`).

3. **Chronological Holdout Results (Sep–Oct 2025, 9,523 rows)**
   - **Baseline (Equipment Median RPM)**: MAE `$229.10` | MedAE `$115.72` | RMSE `$670.66` | R² `0.8069`
   - **Selected Hybrid (55% Tuned ExtraTrees + 45% Tuned LightGBM L1)**: MAE `$119.12` | MedAE `$45.55` | RMSE `$636.94` | R² `0.8258` (Inliers: MAE `$63.38`, MedAE `$44.53`, R² `0.9959`)

## Project Structure

```text
spotter-freight-rate-prediction/
├── config/config.yaml
├── data/                        # Place assessment CSV files here (raw CSVs gitignored)
├── src/
│   ├── data_validation.py       # Schema & integrity checks
│   ├── preprocessing.py         # Leak-free cleaning, imputation & coordinate lookup
│   ├── feature_engineering.py   # Geometry, interactions & cyclic calendar features
│   ├── model_experiments.py     # Multi-model chronological & expanding-window benchmark
│   ├── evaluate.py              # Regression metrics, subgroup analysis & diagnostic plots
│   ├── train.py                 # Optimization, early stopping & full-dataset training
│   ├── predict.py               # Validation & December chart prediction generation
│   ├── pipeline.py              # End-to-end CLI orchestrator
│   └── utils.py
├── tests/test_pipeline.py       # Automated pytest verification suite
├── reports/
│   ├── Spotter_ML_Engineer_Assessment_Report.pdf
│   ├── loom_presentation_script.md
│   ├── metrics_summary.json
│   └── figures/
├── scorer_results/candidate_december.png
├── validation_predictions.csv
├── score.py
└── requirements.txt
```

## Setup & Reproducibility

1. Create and activate a Python 3.11+ virtual environment and install dependencies:
   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate
   # Linux/macOS: source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. Place the assessment datasets (`train_test.csv`, `validation.csv`, `validation_predictions_template.csv`, `december_chart_inputs.csv`) inside `data/`.
3. Run the full reproducible pipeline (benchmark, training, predictions, and official scorer):
   ```bash
   python -m src.pipeline --run-scorer
   ```
   Or run the official scorer directly on generated outputs:
   ```bash
   python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
   ```
4. Run the automated test suite:
   ```bash
   pytest -v
   ```
