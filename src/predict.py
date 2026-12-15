"""Inference module for validation.csv and december_chart_inputs.csv."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.data_validation import inspect_dataframe
from src.train import HybridFreightModel  # noqa: F401 - needed for joblib deserialization
from src.utils import load_config, resolve_path, setup_logger


logger = setup_logger("predict")


def _assert_valid_predictions(preds: np.ndarray, expected_len: int, label: str) -> None:
    if len(preds) != expected_len:
        raise ValueError(f"{label}: expected {expected_len} predictions, got {len(preds)}.")
    if not np.isfinite(preds).all():
        raise ValueError(f"{label}: predictions contain NaN or infinite values.")
    if (preds <= 0).any():
        raise ValueError(f"{label}: predictions contain non-positive values.")


def generate_validation_predictions(
    model: HybridFreightModel,
    validation_path: Path,
    template_path: Path,
    output_path: Path,
) -> pd.DataFrame:
    """Generate and verify 12,000 validation predictions matching template order and IDs."""
    val_df = pd.read_csv(validation_path)
    dq_val = inspect_dataframe(val_df, "validation.csv", is_train=False)
    logger.info("Validated validation.csv: %d rows (%s to %s)", dq_val.rows, dq_val.date_min, dq_val.date_max)

    template_df = pd.read_csv(template_path)
    if list(template_df.columns) != ["load_id", "predicted_rate"]:
        raise ValueError(f"Unexpected template columns: {list(template_df.columns)}")

    preds = model.predict(val_df)
    _assert_valid_predictions(preds, len(val_df), "validation_predictions")

    pred_map = pd.Series(np.round(preds, 2), index=val_df["load_id"].astype(str))
    out_df = template_df.copy()
    out_df["predicted_rate"] = out_df["load_id"].astype(str).map(pred_map)

    if out_df["predicted_rate"].isna().any():
        raise ValueError("Missing predicted_rate after aligning load_id to template.")
    if not out_df["load_id"].equals(val_df["load_id"]):
        logger.info("Aligned prediction ordering strictly to template load_id order.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_path, index=False)
    logger.info("Saved %d validation predictions to %s", len(out_df), output_path)
    return out_df


def generate_december_predictions(
    model: HybridFreightModel,
    december_path: Path,
    output_path: Path,
    copy_path: Path | None = None,
) -> pd.DataFrame:
    """Generate and verify 31 December 2025 chart predictions preserving original 7 columns."""
    dec_df = pd.read_csv(december_path)
    expected_cols = ["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"]
    if list(dec_df.columns) != expected_cols:
        raise ValueError(f"December file must have columns {expected_cols}, got {list(dec_df.columns)}")
    inspect_dataframe(dec_df, "december_chart_inputs.csv", is_train=False)

    preds = model.predict(dec_df)
    _assert_valid_predictions(preds, len(dec_df), "december_predictions")

    out_df = dec_df.copy()
    out_df["predicted_rate"] = np.round(preds, 2)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_path, index=False)
    logger.info("Saved %d December predictions to %s", len(out_df), output_path)

    if copy_path is not None:
        copy_path.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(copy_path, index=False)
    return out_df


def run_prediction(config: dict[str, Any] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load trained model artifact and generate both prediction files."""
    cfg = config or load_config()
    model_path = resolve_path(cfg["paths"]["model_artifact"])
    if not model_path.exists():
        raise FileNotFoundError(f"Trained model artifact not found: {model_path}")

    model: HybridFreightModel = joblib.load(model_path)

    val_out = generate_validation_predictions(
        model=model,
        validation_path=resolve_path(cfg["paths"]["validation_data"]),
        template_path=resolve_path(cfg["paths"]["validation_template"]),
        output_path=resolve_path(cfg["paths"]["validation_predictions"]),
    )
    dec_out = generate_december_predictions(
        model=model,
        december_path=resolve_path(cfg["paths"]["december_inputs"]),
        output_path=resolve_path(cfg["paths"]["december_inputs"]),
        copy_path=resolve_path(cfg["paths"]["december_output_copy"]),
    )
    return val_out, dec_out


if __name__ == "__main__":
    run_prediction()
