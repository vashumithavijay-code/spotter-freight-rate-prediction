# 2–3 Minute Loom Presentation Script (Camera On)
**Target Duration:** ~2 minutes 40 seconds (~390 spoken words)  
**Deliverable Requirement:** Camera-on Loom walkthrough covering EDA findings, data-quality treatments, model selection reasoning, chronological validation, and key implementation details.

---

## Screen-Sharing Sequence

| Time | On-Screen View | Visual Anchor to Highlight |
| :--- | :--- | :--- |
| **0:00 – 0:25** | `reports/Spotter_ML_Engineer_Assessment_Report.pdf` (Page 1) | Title & KPI summary table (48,000 train rows, 9,523 chronological holdout rows, MAE `$119.12` vs. `$229.10` baseline) |
| **0:25 – 1:00** | `reports/figures/eda_quote_signal_trap.png` & `eda_target_distributions.png` | Monthly correlation flip of `quote_signal` and bimodal rate-per-mile outlier gap (`<$1.20` and `>$3.80/mi`) |
| **1:00 – 1:35** | `src/preprocessing.py` & `src/feature_engineering.py` | `FreightPreprocessor` (`abs(weight)`, seasonal `market_index` imputer) and `FreightFeatureEngineer` (geometry + cyclic calendar, excluding `quote_signal`) |
| **1:35 – 2:10** | `reports/Spotter_ML_Engineer_Assessment_Report.pdf` (Pages 4–5) & `reports/figures/residual_analysis.png` | Chronological split (`2025-09-01` cutoff), model comparison table, and inlier R² = `0.9959` diagnostic plot |
| **2:10 – 2:45** | `src/train.py`, `src/predict.py`, & `scorer_results/candidate_december.png` | Final retrain on all 48,000 rows, official `score.py` validation, and December 2025 weekly curve |

---

## Spoken Narration Script

### [0:00 – 0:25] Introduction & Problem Overview
> "Hi Spotter team! Today I’m walking through my freight-rate prediction solution trained on the 48,000 labeled loads from January through October 2025, validated chronologically, and applied to the 12,000 validation loads and the December 2025 Lexington–Fort Wayne lane."

### [0:25 – 1:00] Key EDA Findings & Data-Quality Issues
> "Exploring the data uncovered five critical findings that drove the pipeline design.
> First, 292 training rows and 145 validation rows had negative weights down to minus 47,500 pounds. Comparing their rate-per-mile correlations confirmed these were sign-flip errors, so we recover magnitudes with `abs(weight)` and add an indicator flag, imputing missing weights by equipment median.
> Second—and most importantly—`quote_signal` is a non-stationary trap: it correlates at minus 0.71 with distance in some months, flips to plus 0.72 in others, and collapses to pure noise in August, November, and December. Excluding `quote_signal` prevented a 75% MAE spike in August.
> Third, about 1.4% of loads contain extreme synthetic rate-per-mile outliers below $1.20 or above $3.80 per mile, uncorrelated with any feature.
> Fourth, `validation.csv` introduces eight unseen cities across 12.2% of routes, so our features rely on continuous coordinates, great-circle haversine distance, road circuity, and directional bearings rather than raw city IDs."

### [1:00 – 1:35] Chronological Validation & Feature Engineering
> "Because freight rates drift seasonally and weekly, random splitting would leak market regimes. I used a strict two-month chronological holdout—training on January through August (38,477 loads) and evaluating on September through October (9,523 loads)—matching the two-month November–December validation horizon, alongside four expanding monthly folds. All preprocessing in `src/preprocessing.py`, including same-date and seasonal `market_index` imputation, is fitted strictly on training folds. In `src/feature_engineering.py`, we predict rate-per-mile using inverse/log distance, equipment interactions, continuous route geometry, and cyclic day-of-week and day-of-year harmonics."

### [1:35 – 2:10] Model Selection & Evaluation
> "Across eight model families on the chronological holdout, predicting winsorized rate-per-mile with L1-robust losses dramatically outperformed standard L2 regression. I selected a 55% Tuned ExtraTrees plus 45% Tuned LightGBM L1 hybrid ensemble: ExtraTrees gives smooth seasonal interpolation and the lowest two-month holdout MAE ($117.35), while LightGBM L1 excels on sharp market-index splits across expanding monthly folds. Together, the hybrid cuts holdout MAE by 48% from $229.10 to $119.12, reduces median error to $45.55, and achieves R² of 0.9959 across the 98.5% inlier loads."

### [2:10 – 2:45] Code Walkthrough, Official Scorer & December Chart
> "In `src/train.py`, we calibrate LightGBM iterations via early stopping on August, then retrain the finalized hybrid on all 48,000 rows into `models/freight_rate_model.joblib`. `src/predict.py` generates all 12,000 positive predictions aligned to `validation_predictions_template.csv` and the 31 December inputs. Both our `pytest` suite and official `score.py` pass cleanly, producing `candidate_december.png`—showing realistic mid-week tightening around $800, weekend softening, and late-December holiday cooling. Thank you!"
