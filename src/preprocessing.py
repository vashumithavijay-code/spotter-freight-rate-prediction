"""Leak-free preprocessing for freight rate prediction."""

from __future__ import annotations

from typing import Self

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import HistGradientBoostingRegressor


class FreightPreprocessor(BaseEstimator, TransformerMixin):
    """Clean anomalies, impute missing values, and attach city coordinates without target leakage."""

    def __init__(self) -> None:
        self.city_coords_: dict[str, tuple[float, float]] = {}
        self.mean_lat_: float = 35.6
        self.mean_lon_: float = -90.9
        self.eq_weight_median_: dict[str, float] = {}
        self.global_weight_median_: float = 31400.0
        self.dow_market_median_: dict[int, float] = {}
        self.global_market_median_: float = 1.05
        self.market_imputer_model_: HistGradientBoostingRegressor | None = None
        self.route_counts_: dict[tuple[str, str], int] = {}
        self.pickup_counts_: dict[str, int] = {}
        self.delivery_counts_: dict[str, int] = {}
        self.total_train_rows_: int = 1

    @staticmethod
    def _date_features(dates: pd.Series) -> np.ndarray:
        dt = pd.to_datetime(dates)
        dow = dt.dt.dayofweek.to_numpy(dtype=float)
        doy = dt.dt.dayofyear.to_numpy(dtype=float)
        return np.column_stack([
            np.sin(2.0 * np.pi * dow / 7.0),
            np.cos(2.0 * np.pi * dow / 7.0),
            np.sin(2.0 * np.pi * doy / 365.25),
            np.cos(2.0 * np.pi * doy / 365.25),
        ])

    def fit(self, X: pd.DataFrame, y: np.ndarray | None = None) -> Self:
        """Fit imputation statistics, coordinate lookup, and route counts on training data only."""
        df = X.copy()
        self.total_train_rows_ = max(1, len(df))

        # City coordinate lookup from pickup & delivery
        coords: dict[str, tuple[float, float]] = {}
        if {"pickup", "pickup_lat", "pickup_lon"}.issubset(df.columns):
            p_grp = df.groupby("pickup")[["pickup_lat", "pickup_lon"]].median()
            for city, row in p_grp.iterrows():
                coords[str(city)] = (float(row["pickup_lat"]), float(row["pickup_lon"]))
        if {"delivery", "delivery_lat", "delivery_lon"}.issubset(df.columns):
            d_grp = df.groupby("delivery")[["delivery_lat", "delivery_lon"]].median()
            for city, row in d_grp.iterrows():
                coords.setdefault(str(city), (float(row["delivery_lat"]), float(row["delivery_lon"])))
        self.city_coords_ = coords
        if coords:
            lats = [v[0] for v in coords.values()]
            lons = [v[1] for v in coords.values()]
            self.mean_lat_ = float(np.mean(lats))
            self.mean_lon_ = float(np.mean(lons))

        # Weight: sign-flipped negatives -> abs(weight)
        w_abs = df["weight"].astype(float).abs()
        self.global_weight_median_ = float(w_abs.median())
        self.eq_weight_median_ = (
            w_abs.groupby(df["equipment"]).median().dropna().to_dict()
        )

        # Market index statistics and date-based fallback model
        if "market_index" in df.columns and df["market_index"].notna().any():
            mkt = df["market_index"].astype(float)
            dt = pd.to_datetime(df["date"])
            self.global_market_median_ = float(mkt.median())
            self.dow_market_median_ = mkt.groupby(dt.dt.dayofweek).median().dropna().to_dict()
            valid = mkt.notna()
            X_date = self._date_features(df.loc[valid, "date"])
            model = HistGradientBoostingRegressor(
                max_iter=80, max_depth=4, min_samples_leaf=30, random_state=42
            )
            model.fit(X_date, mkt.loc[valid].to_numpy())
            self.market_imputer_model_ = model

        # Route & city frequencies (features only, never target)
        routes = list(zip(df["pickup"].astype(str), df["delivery"].astype(str)))
        self.route_counts_ = pd.Series(routes).value_counts().to_dict()
        self.pickup_counts_ = df["pickup"].astype(str).value_counts().to_dict()
        self.delivery_counts_ = df["delivery"].astype(str).value_counts().to_dict()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply learned cleaning, coordinate lookup, and imputation."""
        df = X.copy()

        # Coordinates: preserve provided values, backfill from learned lookup if absent
        for prefix in ("pickup", "delivery"):
            lat_col, lon_col = f"{prefix}_lat", f"{prefix}_lon"
            if lat_col not in df.columns or lon_col not in df.columns:
                mapped = df[prefix].astype(str).map(
                    lambda c: self.city_coords_.get(c, (self.mean_lat_, self.mean_lon_))
                )
                df[lat_col] = [pair[0] for pair in mapped]
                df[lon_col] = [pair[1] for pair in mapped]
            else:
                df[lat_col] = df[lat_col].astype(float)
                df[lon_col] = df[lon_col].astype(float)

        # Weight cleaning: recover sign-flipped weights via abs(), track flags, impute by equipment
        w_raw = pd.to_numeric(df["weight"], errors="coerce").astype(float)
        df["weight_missing"] = w_raw.isna().astype(float)
        df["weight_was_negative"] = (w_raw < 0).astype(float)
        w_abs = w_raw.abs()
        eq_fill = df["equipment"].map(self.eq_weight_median_).fillna(self.global_weight_median_)
        df["weight_clean"] = w_abs.fillna(eq_fill)

        # Market index imputation: same-date batch median -> learned date-based fallback
        if "market_index" in df.columns:
            mkt = pd.to_numeric(df["market_index"], errors="coerce").astype(float)
            df["market_index_missing"] = mkt.isna().astype(float)
            same_day_med = mkt.groupby(df["date"]).transform("median")
            mkt = mkt.fillna(same_day_med)
        else:
            mkt = pd.Series(np.nan, index=df.index, dtype=float)
            df["market_index_missing"] = 1.0

        if mkt.isna().any():
            if self.market_imputer_model_ is not None:
                X_date = self._date_features(df.loc[mkt.isna(), "date"])
                mkt.loc[mkt.isna()] = self.market_imputer_model_.predict(X_date)
            else:
                dow = pd.to_datetime(df.loc[mkt.isna(), "date"]).dt.dayofweek
                mkt.loc[mkt.isna()] = dow.map(self.dow_market_median_).fillna(self.global_market_median_)
        df["market_index_clean"] = mkt

        # Route & city frequencies (normalized by training size)
        routes = list(zip(df["pickup"].astype(str), df["delivery"].astype(str)))
        df["route_freq"] = np.array([self.route_counts_.get(r, 0) for r in routes], dtype=float) / self.total_train_rows_
        df["pickup_freq"] = df["pickup"].astype(str).map(self.pickup_counts_).fillna(0.0).to_numpy(dtype=float) / self.total_train_rows_
        df["delivery_freq"] = df["delivery"].astype(str).map(self.delivery_counts_).fillna(0.0).to_numpy(dtype=float) / self.total_train_rows_

        return df
