"""Model experimentation across baseline, linear, bagging, and boosting models."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from src.evaluate import compute_regression_metrics, save_model_comparison_plot
from src.feature_engineering import FreightFeatureEngineer
from src.preprocessing import FreightPreprocessor
from src.utils import load_config, resolve_path, set_global_seed, setup_logger


logger = setup_logger("model_experiments")


class EquipmentMedianRPMBaseline:
    """Simple interpretable baseline predicting median RPM per equipment type."""

    def __init__(self) -> None:
        self.eq_rpm_: dict[str, float] = {}
        self.global_rpm_: float = 2.15

    def fit(self, df: pd.DataFrame, y_rate: np.ndarray) -> "EquipmentMedianRPMBaseline":
        rpm = pd.Series(y_rate, index=df.index) / df["distance"].to_numpy(dtype=float)
        self.global_rpm_ = float(rpm.median())
        self.eq_rpm_ = rpm.groupby(df["equipment"]).median().to_dict()
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        rpm_pred = df["equipment"].map(self.eq_rpm_).fillna(self.global_rpm_).to_numpy(dtype=float)
        return np.clip(rpm_pred * df["distance"].to_numpy(dtype=float), 1.0, None)


def _prepare_matrices(
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    use_cyclic_doy: bool = True,
    use_route_freq: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    prep = FreightPreprocessor().fit(tr_df)
    tr_clean = prep.transform(tr_df)
    va_clean = prep.transform(va_df)
    fe = FreightFeatureEngineer(
        use_cyclic_doy=use_cyclic_doy,
        use_route_frequency=use_route_freq,
    ).fit(tr_clean)
    return fe.transform(tr_clean), fe.transform(va_clean)


def run_benchmark(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Compare candidate model families on the primary chronological split and expanding CV."""
    cfg = config or load_config()
    seed = int(cfg["project"]["random_seed"])
    set_global_seed(seed)

    df = pd.read_csv(resolve_path(cfg["paths"]["train_data"]))
    df["date_dt"] = pd.to_datetime(df["date"])
    cutoff = pd.Timestamp(cfg["validation"]["primary_cutoff_date"])

    tr_df = df[df["date_dt"] < cutoff].copy()
    va_df = df[df["date_dt"] >= cutoff].copy()
    y_tr = tr_df["posted_rate"].to_numpy(dtype=float)
    y_va = va_df["posted_rate"].to_numpy(dtype=float)
    dist_tr = tr_df["distance"].to_numpy(dtype=float)
    dist_va = va_df["distance"].to_numpy(dtype=float)

    X_tr, X_va = _prepare_matrices(
        tr_df,
        va_df,
        use_cyclic_doy=cfg["features"]["use_cyclic_doy"],
        use_route_freq=cfg["features"]["use_route_frequency"],
    )

    results: list[dict[str, Any]] = []

    # 1. Baseline: Equipment Median RPM
    t0 = time.perf_counter()
    base = EquipmentMedianRPMBaseline().fit(tr_df, y_tr)
    p_base = base.predict(va_df)
    m_base = compute_regression_metrics(y_va, p_base)
    results.append({"model": "Baseline (Equip Median RPM)", "seconds": round(time.perf_counter() - t0, 2), **m_base})

    # 2. Ridge Regression (predicting log posted_rate)
    t0 = time.perf_counter()
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_va_s = scaler.transform(X_va)
    ridge = Ridge(alpha=10.0)
    ridge.fit(X_tr_s, np.log(y_tr))
    p_ridge = np.clip(np.exp(ridge.predict(X_va_s)), 1.0, None)
    m_ridge = compute_regression_metrics(y_va, p_ridge)
    results.append({"model": "Ridge (log target)", "seconds": round(time.perf_counter() - t0, 2), **m_ridge})

    # 3. Random Forest (predicting RPM)
    t0 = time.perf_counter()
    rf = RandomForestRegressor(
        n_estimators=150, max_depth=18, min_samples_leaf=5, n_jobs=-1, random_state=seed
    )
    rf.fit(X_tr, y_tr / dist_tr)
    p_rf = np.clip(rf.predict(X_va) * dist_va, 1.0, None)
    m_rf = compute_regression_metrics(y_va, p_rf)
    results.append({"model": "Random Forest (RPM)", "seconds": round(time.perf_counter() - t0, 2), **m_rf})

    # 4. Extra Trees (predicting RPM)
    t0 = time.perf_counter()
    et = ExtraTreesRegressor(
        n_estimators=150, max_depth=18, min_samples_leaf=5, n_jobs=-1, random_state=seed
    )
    et.fit(X_tr, y_tr / dist_tr)
    p_et = np.clip(et.predict(X_va) * dist_va, 1.0, None)
    m_et = compute_regression_metrics(y_va, p_et)
    results.append({"model": "Extra Trees (RPM)", "seconds": round(time.perf_counter() - t0, 2), **m_et})

    # 5. HistGradientBoosting (L1 / absolute_error on RPM)
    t0 = time.perf_counter()
    hgb = HistGradientBoostingRegressor(
        loss="absolute_error",
        max_iter=500,
        learning_rate=0.05,
        max_leaf_nodes=63,
        min_samples_leaf=20,
        random_state=seed,
    )
    hgb.fit(X_tr, y_tr / dist_tr)
    p_hgb = np.clip(hgb.predict(X_va) * dist_va, 1.0, None)
    m_hgb = compute_regression_metrics(y_va, p_hgb)
    results.append({"model": "HistGBR (L1 RPM)", "seconds": round(time.perf_counter() - t0, 2), **m_hgb})

    # 6. XGBoost (L1 / absoluteerror on RPM)
    t0 = time.perf_counter()
    xgbm = xgb.XGBRegressor(
        objective="reg:absoluteerror",
        n_estimators=600,
        learning_rate=0.05,
        max_depth=7,
        subsample=0.85,
        colsample_bytree=0.85,
        tree_method="hist",
        n_jobs=-1,
        random_state=seed,
    )
    xgbm.fit(X_tr, y_tr / dist_tr)
    p_xgb = np.clip(xgbm.predict(X_va) * dist_va, 1.0, None)
    m_xgb = compute_regression_metrics(y_va, p_xgb)
    results.append({"model": "XGBoost (L1 RPM)", "seconds": round(time.perf_counter() - t0, 2), **m_xgb})

    # 7. LightGBM (L2 on RPM for direct comparison)
    t0 = time.perf_counter()
    lgb_l2 = lgb.LGBMRegressor(
        objective="regression",
        n_estimators=600,
        learning_rate=0.05,
        num_leaves=63,
        subsample=0.85,
        colsample_bytree=0.85,
        n_jobs=-1,
        random_state=seed,
        verbose=-1,
    )
    lgb_l2.fit(X_tr, y_tr / dist_tr)
    p_lgb_l2 = np.clip(lgb_l2.predict(X_va) * dist_va, 1.0, None)
    m_lgb_l2 = compute_regression_metrics(y_va, p_lgb_l2)
    results.append({"model": "LightGBM (L2 RPM)", "seconds": round(time.perf_counter() - t0, 2), **m_lgb_l2})

    # 8. LightGBM (L1 on RPM)
    t0 = time.perf_counter()
    lgb_l1 = lgb.LGBMRegressor(
        objective="regression_l1",
        n_estimators=600,
        learning_rate=0.05,
        num_leaves=63,
        subsample=0.85,
        colsample_bytree=0.85,
        n_jobs=-1,
        random_state=seed,
        verbose=-1,
    )
    lgb_l1.fit(X_tr, y_tr / dist_tr)
    p_lgb_l1 = np.clip(lgb_l1.predict(X_va) * dist_va, 1.0, None)
    m_lgb_l1 = compute_regression_metrics(y_va, p_lgb_l1)
    results.append({"model": "LightGBM (L1 RPM)", "seconds": round(time.perf_counter() - t0, 2), **m_lgb_l1})

    for row in sorted(results, key=lambda r: r["MAE"]):
        logger.info(
            "%-28s | MAE=%6.2f | MedAE=%5.2f | RMSE=%6.2f | R2=%.4f | %.1fs",
            row["model"], row["MAE"], row["MedAE"], row["RMSE"], row["R2"], row["seconds"],
        )

    # Expanding-window CV for top 3 boosting families
    expanding_results: list[dict[str, Any]] = []
    for fold_start_str in cfg["validation"]["expanding_folds"]:
        f_start = pd.Timestamp(fold_start_str)
        f_end = f_start + pd.offsets.MonthEnd(1)
        f_tr = df[df["date_dt"] < f_start].copy()
        f_va = df[(df["date_dt"] >= f_start) & (df["date_dt"] <= f_end)].copy()
        X_ftr, X_fva = _prepare_matrices(
            f_tr, f_va,
            use_cyclic_doy=cfg["features"]["use_cyclic_doy"],
            use_route_freq=cfg["features"]["use_route_frequency"],
        )
        y_ftr = f_tr["posted_rate"].to_numpy(dtype=float) / f_tr["distance"].to_numpy(dtype=float)
        y_fva = f_va["posted_rate"].to_numpy(dtype=float)
        d_fva = f_va["distance"].to_numpy(dtype=float)

        for name, mdl in [
            ("HistGBR (L1 RPM)", HistGradientBoostingRegressor(loss="absolute_error", max_iter=500, learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=20, random_state=seed)),
            ("XGBoost (L1 RPM)", xgb.XGBRegressor(objective="reg:absoluteerror", n_estimators=600, learning_rate=0.05, max_depth=7, subsample=0.85, colsample_bytree=0.85, tree_method="hist", n_jobs=-1, random_state=seed)),
            ("LightGBM (L1 RPM)", lgb.LGBMRegressor(objective="regression_l1", n_estimators=600, learning_rate=0.05, num_leaves=63, subsample=0.85, colsample_bytree=0.85, n_jobs=-1, random_state=seed, verbose=-1)),
        ]:
            mdl.fit(X_ftr, y_ftr)
            pred = np.clip(mdl.predict(X_fva) * d_fva, 1.0, None)
            m = compute_regression_metrics(y_fva, pred)
            expanding_results.append({"fold": fold_start_str[:7], "model": name, "train_rows": len(f_tr), "val_rows": len(f_va), **m})

    fig_path = resolve_path(cfg["paths"]["figures_dir"]) / "model_comparison.png"
    save_model_comparison_plot(results, fig_path)

    return {
        "split": {
            "cutoff_date": str(cutoff.date()),
            "train_rows": int(len(tr_df)),
            "val_rows": int(len(va_df)),
        },
        "holdout_comparison": sorted(results, key=lambda r: r["MAE"]),
        "expanding_window_cv": expanding_results,
    }


if __name__ == "__main__":
    summary = run_benchmark()
    out_path = resolve_path("reports/benchmark_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
