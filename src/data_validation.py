"""Schema validation and data-quality inspection utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd


TRAIN_REQUIRED_COLUMNS = [
    "load_id",
    "pickup",
    "delivery",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "distance",
    "equipment",
    "weight",
    "date",
    "market_index",
    "quote_signal",
    "posted_rate",
]

VALIDATION_REQUIRED_COLUMNS = [c for c in TRAIN_REQUIRED_COLUMNS if c != "posted_rate"]

INFERENCE_MIN_COLUMNS = ["pickup", "delivery", "distance", "equipment", "weight", "date"]


@dataclass
class DataQualityReport:
    """Summary of schema and quality checks on an input DataFrame."""

    rows: int
    columns: int
    missing_counts: dict[str, int]
    duplicate_rows: int
    duplicate_load_ids: int
    negative_weights: int
    nonpositive_distances: int
    nonpositive_targets: int
    date_min: str
    date_max: str


def validate_columns(df: pd.DataFrame, required: Iterable[str], dataset_name: str) -> None:
    """Raise ValueError if any required column is missing."""
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{dataset_name} is missing required columns: {missing}")


def validate_load_ids(df: pd.DataFrame, dataset_name: str) -> None:
    """Ensure load_id values are non-null and unique when present."""
    if "load_id" not in df.columns:
        return
    if df["load_id"].isna().any():
        raise ValueError(f"{dataset_name} contains missing load_id values.")
    if df["load_id"].duplicated().any():
        dup_count = int(df["load_id"].duplicated().sum())
        raise ValueError(f"{dataset_name} contains {dup_count} duplicate load_id values.")


def inspect_dataframe(df: pd.DataFrame, dataset_name: str, is_train: bool = True) -> DataQualityReport:
    """Validate schema and compute data-quality diagnostics."""
    required = TRAIN_REQUIRED_COLUMNS if is_train else INFERENCE_MIN_COLUMNS
    validate_columns(df, required, dataset_name)
    validate_load_ids(df, dataset_name)

    parsed_dates = pd.to_datetime(df["date"], errors="coerce")
    if parsed_dates.isna().any():
        raise ValueError(f"{dataset_name} contains unparseable date values.")

    if (pd.to_numeric(df["distance"], errors="coerce") <= 0).any() or df["distance"].isna().any():
        raise ValueError(f"{dataset_name} contains missing or non-positive distance values.")

    nonpositive_targets = 0
    if is_train:
        targets = pd.to_numeric(df["posted_rate"], errors="coerce")
        if targets.isna().any() or not np.isfinite(targets).all():
            raise ValueError(f"{dataset_name} contains NaN or infinite posted_rate values.")
        nonpositive_targets = int((targets <= 0).sum())
        if nonpositive_targets > 0:
            raise ValueError(f"{dataset_name} contains {nonpositive_targets} non-positive posted_rate values.")

    return DataQualityReport(
        rows=int(len(df)),
        columns=int(df.shape[1]),
        missing_counts={col: int(cnt) for col, cnt in df.isna().sum().items() if cnt > 0},
        duplicate_rows=int(df.duplicated().sum()),
        duplicate_load_ids=int(df["load_id"].duplicated().sum()) if "load_id" in df.columns else 0,
        negative_weights=int((df["weight"].dropna() < 0).sum()),
        nonpositive_distances=int((df["distance"] <= 0).sum()),
        nonpositive_targets=nonpositive_targets,
        date_min=str(parsed_dates.min().date()),
        date_max=str(parsed_dates.max().date()),
    )
