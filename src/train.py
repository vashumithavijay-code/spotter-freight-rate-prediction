"""Training, optimization validation, residual diagnostics, and final artifact serialization."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

from src.data_validation import inspect_dataframe
from src.evaluate import (
    compute_regression_metrics,
    evaluate_subgroups,
    save_feature_importance_plot,
    save_residual_analysis_plot,
)
from src.feature_engineering import FreightFeatureEngineer
from src.preprocessing import FreightPreprocessor
from src.utils import load_config, resolve_path, set_global_seed, setup_logger


logger = setup_logger("train")


class HybridFreightModel:
    """Encapsulated leak-free preprocessing, feature engineering, and ET + LGBM RPM ensemble."""

    def __init__(
        self,
        preprocessor: FreightPreprocessor,
        feature_engineer: FreightFeatureEngineer,
        et_model: ExtraTreesRegressor,
        lgb_model: lgb.LGBMRegressor,
        weight_et: float = 0.55,
        min_predicted_rate: float = 1.0,
    ) -> None:
        self.preprocessor = preprocessor
        self.feature_engineer = feature_engineer
        self.et_model = et_model
        self.lgb_model = lgb_model
        self.weight_et = float(weight_et)
        self.min_predicted_rate = float(min_predicted_rate)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Predict positive finite freight rates ($) for raw input rows."""
        clean_df = self.preprocessor.transform(df)
        X = self.feature_engineer.transform(clean_df)
        dist = clean_df["distance"].to_numpy(dtype=float)
        rpm_et = self.et_model.predict(X)
        rpm_lgb = self.lgb_model.predict(X)
        rpm_blend = self.weight_et * rpm_et + (1.0 - self.weight_et) * rpm_lgb
        preds = rpm_blend * dist
        if not np.isfinite(preds).all():
            raise ValueError("Model generated non-finite predictions.")
        return np.clip(preds, self.min_predicted_rate, None)


def _fit_hybrid(
    train_df: pd.DataFrame,
    cfg: dict[str, Any],
    lgb_n_estimators: int | None = None,
) -> HybridFreightModel:
    """Fit preprocessor, feature engineer, ExtraTrees, and LightGBM on a training DataFrame."""
    seed = int(cfg["project"]["random_seed"])
    t_cfg = cfg["training"]
    f_cfg = cfg["features"]

    prep = FreightPreprocessor().fit(train_df)
    clean_train = prep.transform(train_df)
    fe = FreightFeatureEngineer(
        use_cyclic_doy=bool(f_cfg["use_cyclic_doy"]),
        use_route_frequency=bool(f_cfg["use_route_frequency"]),
    ).fit(clean_train)
    X_train = fe.transform(clean_train)

    dist = train_df["distance"].to_numpy(dtype=float)
    rpm_raw = train_df["posted_rate"].to_numpy(dtype=float) / dist
    rpm_target = np.clip(
        rpm_raw,
        float(t_cfg["rpm_winsor_lower"]),
        float(t_cfg["rpm_winsor_upper"]),
    )

    et_params = t_cfg["extra_trees"]
    et_model = ExtraTreesRegressor(
        n_estimators=int(et_params["n_estimators"]),
        max_depth=int(et_params["max_depth"]),
        min_samples_leaf=int(et_params["min_samples_leaf"]),
        max_features=float(et_params["max_features"]),
        n_jobs=-1,
        random_state=seed,
    )
    et_model.fit(X_train, rpm_target)

    lgb_params = dict(t_cfg["lightgbm"])
    if lgb_n_estimators is not None:
        lgb_params["n_estimators"] = int(lgb_n_estimators)
    lgb_model = lgb.LGBMRegressor(
        **lgb_params,
        n_jobs=-1,
        random_state=seed,
        verbose=-1,
    )
    lgb_model.fit(X_train, rpm_target)

    return HybridFreightModel(
        preprocessor=prep,
        feature_engineer=fe,
        et_model=et_model,
        lgb_model=lgb_model,
        weight_et=float(t_cfg["blend_weight_et"]),
        min_predicted_rate=float(t_cfg["min_predicted_rate"]),
    )


def _find_early_stopped_lgb_iters(train_df: pd.DataFrame, cfg: dict[str, Any]) -> int:
    """Use chronological inner split to find optimal LightGBM iteration count with early stopping."""
    seed = int(cfg["project"]["random_seed"])
    t_cfg = cfg["training"]
    f_cfg = cfg["features"]
    es_cut = pd.Timestamp(cfg["validation"]["inner_early_stop_date"])
    dt = pd.to_datetime(train_df["date"])

    in_tr = train_df[dt < es_cut].copy()
    in_va = train_df[dt >= es_cut].copy()

    prep = FreightPreprocessor().fit(in_tr)
    fe = FreightFeatureEngineer(
        use_cyclic_doy=bool(f_cfg["use_cyclic_doy"]),
        use_route_frequency=bool(f_cfg["use_route_frequency"]),
    )
    clean_tr = prep.transform(in_tr)
    clean_va = prep.transform(in_va)
    fe.fit(clean_tr)
    X_tr = fe.transform(clean_tr)
    X_va = fe.transform(clean_va)

    y_tr = np.clip(
        in_tr["posted_rate"].to_numpy(dtype=float) / in_tr["distance"].to_numpy(dtype=float),
        float(t_cfg["rpm_winsor_lower"]),
        float(t_cfg["rpm_winsor_upper"]),
    )
    y_va = np.clip(
        in_va["posted_rate"].to_numpy(dtype=float) / in_va["distance"].to_numpy(dtype=float),
        float(t_cfg["rpm_winsor_lower"]),
        float(t_cfg["rpm_winsor_upper"]),
    )

    lgb_params = dict(t_cfg["lightgbm"])
    lgb_params["n_estimators"] = 2000
    probe = lgb.LGBMRegressor(**lgb_params, n_jobs=-1, random_state=seed, verbose=-1)
    probe.fit(
        X_tr,
        y_tr,
        eval_set=[(X_va, y_va)],
        callbacks=[lgb.early_stopping(80, verbose=False)],
    )
    best_iter = int(probe.best_iteration_ or t_cfg["lightgbm"]["n_estimators"])
    logger.info("Early stopping selected LightGBM n_estimators=%d", best_iter)
    return best_iter


def train_and_evaluate(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Validate optimization on chronological holdout, then train final model on all labeled data."""
    cfg = config or load_config()
    seed = int(cfg["project"]["random_seed"])
    set_global_seed(seed)

    train_path = resolve_path(cfg["paths"]["train_data"])
    df = pd.read_csv(train_path)
    dq_report = inspect_dataframe(df, "train_test.csv", is_train=True)
    logger.info("Validated train_test.csv: %d rows, %s to %s", dq_report.rows, dq_report.date_min, dq_report.date_max)

    df["date_dt"] = pd.to_datetime(df["date"])
    cutoff = pd.Timestamp(cfg["validation"]["primary_cutoff_date"])
    tr_df = df[df["date_dt"] < cutoff].drop(columns=["date_dt"]).copy()
    va_df = df[df["date_dt"] >= cutoff].drop(columns=["date_dt"]).copy()

    # 1. Early stopping calibration on training fold only
    best_lgb_iters = _find_early_stopped_lgb_iters(tr_df, cfg)

    # 2. Fit tuned hybrid on chronological training fold and evaluate on holdout
    holdout_model = _fit_hybrid(tr_df, cfg, lgb_n_estimators=best_lgb_iters)
    clean_va = holdout_model.preprocessor.transform(va_df)
    X_va = holdout_model.feature_engineer.transform(clean_va)
    dist_va = clean_va["distance"].to_numpy(dtype=float)

    y_va = va_df["posted_rate"].to_numpy(dtype=float)
    pred_et = np.clip(holdout_model.et_model.predict(X_va) * dist_va, 1.0, None)
    pred_lgb = np.clip(holdout_model.lgb_model.predict(X_va) * dist_va, 1.0, None)
    pred_blend = holdout_model.predict(va_df)

    metrics_et = compute_regression_metrics(y_va, pred_et)
    metrics_lgb = compute_regression_metrics(y_va, pred_lgb)
    metrics_blend = compute_regression_metrics(y_va, pred_blend)

    logger.info("Holdout Tuned ExtraTrees  | MAE=%.2f | MedAE=%.2f | RMSE=%.2f | R2=%.4f", metrics_et["MAE"], metrics_et["MedAE"], metrics_et["RMSE"], metrics_et["R2"])
    logger.info("Holdout Tuned LightGBM L1 | MAE=%.2f | MedAE=%.2f | RMSE=%.2f | R2=%.4f", metrics_lgb["MAE"], metrics_lgb["MedAE"], metrics_lgb["RMSE"], metrics_lgb["R2"])
    logger.info("Holdout Tuned Hybrid Blend| MAE=%.2f | MedAE=%.2f | RMSE=%.2f | R2=%.4f", metrics_blend["MAE"], metrics_blend["MedAE"], metrics_blend["RMSE"], metrics_blend["R2"])

    # Inlier-only diagnostic on holdout (rpm in [1.2, 3.8])
    va_rpm = y_va / dist_va
    inlier_mask = (va_rpm >= 1.2) & (va_rpm <= 3.8)
    metrics_blend_inlier = compute_regression_metrics(y_va[inlier_mask], pred_blend[inlier_mask])

    subgroups = evaluate_subgroups(va_df, y_va, pred_blend)

    # Expanding-window CV for the tuned hybrid vs components
    expanding_cv: list[dict[str, Any]] = []
    for f_str in cfg["validation"]["expanding_folds"]:
        f_start = pd.Timestamp(f_str)
        f_end = f_start + pd.offsets.MonthEnd(1)
        f_tr = df[df["date_dt"] < f_start].drop(columns=["date_dt"]).copy()
        f_va = df[(df["date_dt"] >= f_start) & (df["date_dt"] <= f_end)].drop(columns=["date_dt"]).copy()
        f_mdl = _fit_hybrid(f_tr, cfg, lgb_n_estimators=best_lgb_iters)
        c_fva = f_mdl.preprocessor.transform(f_va)
        X_fva = f_mdl.feature_engineer.transform(c_fva)
        d_fva = c_fva["distance"].to_numpy(dtype=float)
        y_fva = f_va["posted_rate"].to_numpy(dtype=float)
        p_et = np.clip(f_mdl.et_model.predict(X_fva) * d_fva, 1.0, None)
        p_lgb = np.clip(f_mdl.lgb_model.predict(X_fva) * d_fva, 1.0, None)
        p_hyb = f_mdl.predict(f_va)
        for lbl, pr in [("Tuned ExtraTrees", p_et), ("Tuned LightGBM L1", p_lgb), ("Tuned Hybrid Blend", p_hyb)]:
            expanding_cv.append({"fold": f_str[:7], "model": lbl, **compute_regression_metrics(y_fva, pr)})

    # Save diagnostic plots from chronological holdout
    fig_dir = resolve_path(cfg["paths"]["figures_dir"])
    save_residual_analysis_plot(va_df, y_va, pred_blend, fig_dir / "residual_analysis.png")

    et_imp = holdout_model.et_model.feature_importances_
    lgb_imp = holdout_model.lgb_model.feature_importances_.astype(float)
    et_norm = et_imp / max(float(et_imp.sum()), 1e-12)
    lgb_norm = lgb_imp / max(float(lgb_imp.sum()), 1e-12)
    blended_imp = 0.55 * et_norm + 0.45 * lgb_norm
    save_feature_importance_plot(
        holdout_model.feature_engineer.feature_names_,
        blended_imp,
        fig_dir / "feature_importance.png",
    )

    # 3. Phase 7: Retrain final selected model on 100% of labeled train_test.csv (48,000 rows)
    df_full = df.drop(columns=["date_dt"]).copy()
    final_model = _fit_hybrid(df_full, cfg, lgb_n_estimators=best_lgb_iters)

    artifact_path = resolve_path(cfg["paths"]["model_artifact"])
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, artifact_path)
    logger.info("Saved final production model trained on %d rows to %s", len(df_full), artifact_path)

    # Load benchmark summary if present
    bench_path = resolve_path(cfg["paths"]["benchmark_results"])
    benchmark_data = {}
    if bench_path.exists():
        with bench_path.open("r", encoding="utf-8") as fh:
            benchmark_data = json.load(fh)

    summary = {
        "data_quality": asdict(dq_report),
        "chronological_split": {
            "cutoff_date": str(cutoff.date()),
            "train_rows": int(len(tr_df)),
            "holdout_rows": int(len(va_df)),
            "full_retrain_rows": int(len(df_full)),
        },
        "tuned_holdout_metrics": {
            "extra_trees": metrics_et,
            "lightgbm_l1": metrics_lgb,
            "hybrid_blend": metrics_blend,
            "hybrid_blend_inliers_only": metrics_blend_inlier,
            "inlier_fraction": float(inlier_mask.mean()),
            "early_stopped_lgb_iters": best_lgb_iters,
        },
        "expanding_window_tuned": expanding_cv,
        "subgroups_hybrid_holdout": subgroups,
        "benchmark_comparison": benchmark_data.get("holdout_comparison", []),
    }

    metrics_path = resolve_path(cfg["paths"]["metrics_summary"])
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    logger.info("Wrote evaluation & training summary to %s", metrics_path)
    return summary


if __name__ == "__main__":
    train_and_evaluate()
