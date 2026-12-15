"""Evaluation metrics, subgroup diagnostics, and diagnostic visualizations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    median_absolute_error,
    r2_score,
    root_mean_squared_error,
)


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute core regression metrics on positive rate predictions."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    residual = y_pred_arr - y_true_arr
    return {
        "MAE": float(mean_absolute_error(y_true_arr, y_pred_arr)),
        "RMSE": float(root_mean_squared_error(y_true_arr, y_pred_arr)),
        "MedAE": float(median_absolute_error(y_true_arr, y_pred_arr)),
        "R2": float(r2_score(y_true_arr, y_pred_arr)),
        "MAPE_pct": float(mean_absolute_percentage_error(y_true_arr, y_pred_arr) * 100.0),
        "Mean_Bias": float(np.mean(residual)),
    }


def evaluate_subgroups(
    df_eval: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, list[dict[str, Any]]]:
    """Evaluate predictions across equipment, distance ranges, months, and major routes."""
    work = df_eval.copy()
    work["y_true"] = np.asarray(y_true, dtype=float)
    work["y_pred"] = np.asarray(y_pred, dtype=float)
    work["month"] = pd.to_datetime(work["date"]).dt.to_period("M").astype(str)
    work["dist_bin"] = pd.cut(
        work["distance"],
        bins=[0, 400, 1000, 1800, 10000],
        labels=["0-400 mi", "400-1000 mi", "1000-1800 mi", "1800+ mi"],
    ).astype(str)
    work["route"] = work["pickup"].astype(str) + " -> " + work["delivery"].astype(str)

    def _summarize(group_col: str, min_count: int = 1) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for key, grp in work.groupby(group_col, observed=False):
            if len(grp) < min_count:
                continue
            metrics = compute_regression_metrics(grp["y_true"].to_numpy(), grp["y_pred"].to_numpy())
            metrics["segment"] = str(key)
            metrics["count"] = int(len(grp))
            rows.append(metrics)
        return rows

    major_routes = _summarize("route", min_count=8)
    major_routes.sort(key=lambda r: r["count"], reverse=True)

    return {
        "by_equipment": _summarize("equipment"),
        "by_distance": _summarize("dist_bin"),
        "by_month": _summarize("month"),
        "by_major_route": major_routes[:10],
    }


def save_model_comparison_plot(results: list[dict[str, Any]], output_path: Path) -> None:
    """Plot MAE, MedAE, and RMSE across evaluated models."""
    df_res = pd.DataFrame(results).sort_values("MAE", ascending=True)
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=160)

    for ax, metric, title in [
        (axes[0], "MAE", "Holdout MAE ($)"),
        (axes[1], "MedAE", "Holdout Median AE ($)"),
        (axes[2], "RMSE", "Holdout RMSE ($)"),
    ]:
        colors = ["#064A56" if i == 0 else "#7FA6AD" for i in range(len(df_res))]
        ax.barh(df_res["model"], df_res[metric], color=colors)
        ax.invert_yaxis()
        ax.set_title(title)
        ax.set_xlabel("$")
        for idx, val in enumerate(df_res[metric]):
            ax.text(val * 1.01, idx, f"{val:.1f}", va="center", fontsize=8)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def save_residual_analysis_plot(
    df_eval: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: Path,
) -> None:
    """Create 4-panel residual diagnostic plot on chronological holdout."""
    sns.set_theme(style="whitegrid", context="notebook")
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    resid = y_p - y_t
    rpm_true = y_t / df_eval["distance"].to_numpy(dtype=float)
    inlier_mask = (rpm_true >= 1.2) & (rpm_true <= 3.8)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=160)

    # Panel 1: Predicted vs Actual
    axes[0, 0].scatter(y_t[inlier_mask], y_p[inlier_mask], s=8, alpha=0.25, color="#064A56", label="Inliers")
    axes[0, 0].scatter(y_t[~inlier_mask], y_p[~inlier_mask], s=14, alpha=0.6, color="#D62728", label="Rate Outliers")
    lim = max(float(np.percentile(y_t, 99)), float(np.percentile(y_p, 99)))
    axes[0, 0].plot([0, lim], [0, lim], "k--", linewidth=1)
    axes[0, 0].set_xlim(0, lim * 1.05)
    axes[0, 0].set_ylim(0, lim * 1.05)
    axes[0, 0].set_title("Predicted vs Actual Posted Rate")
    axes[0, 0].set_xlabel("Actual posted_rate ($)")
    axes[0, 0].set_ylabel("Predicted rate ($)")
    axes[0, 0].legend()

    # Panel 2: Residual vs Distance (inliers)
    dist = df_eval["distance"].to_numpy(dtype=float)
    axes[0, 1].scatter(dist[inlier_mask], resid[inlier_mask], s=8, alpha=0.25, color="#1F7A8C")
    axes[0, 1].axhline(0, color="black", linestyle="--", linewidth=1)
    axes[0, 1].set_title("Inlier Residuals vs Distance")
    axes[0, 1].set_xlabel("Distance (miles)")
    axes[0, 1].set_ylabel("Residual (Pred - Actual $)")

    # Panel 3: Inlier Residual Distribution
    sns.histplot(resid[inlier_mask], bins=60, ax=axes[1, 0], color="#064A56")
    axes[1, 0].axvline(0, color="red", linestyle="--", linewidth=1)
    axes[1, 0].set_title("Inlier Residual Distribution")
    axes[1, 0].set_xlabel("Residual (Pred - Actual $)")

    # Panel 4: Residuals by Equipment
    eq_df = pd.DataFrame({
        "equipment": df_eval["equipment"].to_numpy()[inlier_mask],
        "abs_error": np.abs(resid[inlier_mask]),
    })
    sns.boxplot(data=eq_df, x="equipment", y="abs_error", hue="equipment", legend=False, ax=axes[1, 1], palette="crest")
    axes[1, 1].set_ylim(0, np.percentile(eq_df["abs_error"], 97))
    axes[1, 1].set_title("Inlier Absolute Error by Equipment")
    axes[1, 1].set_ylabel("Absolute Error ($)")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def save_feature_importance_plot(
    feature_names: list[str],
    importances: np.ndarray,
    output_path: Path,
    top_n: int = 20,
) -> None:
    """Plot top-N feature importances for the final selected model."""
    imp_df = (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .head(top_n)
    )
    sns.set_theme(style="whitegrid", context="notebook")
    fig, ax = plt.subplots(figsize=(9, 6), dpi=160)
    ax.barh(imp_df["feature"], imp_df["importance"], color="#064A56")
    ax.invert_yaxis()
    ax.set_title(f"Top {top_n} Feature Importances (Selected Model)")
    ax.set_xlabel("Split / Gain Importance")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
