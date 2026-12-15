"""Feature engineering for freight rate prediction."""

from __future__ import annotations

from typing import Self

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.utils import initial_bearing_rad, haversine_miles


class FreightFeatureEngineer(BaseEstimator, TransformerMixin):
    """Build domain, geographic, interaction, and cyclic calendar features.

    Deliberately excludes `quote_signal` (non-stationary regime-flipping proxy)
    and `load_id` (sequential chronological identifier).
    """

    def __init__(
        self,
        use_cyclic_doy: bool = True,
        use_route_frequency: bool = True,
    ) -> None:
        self.use_cyclic_doy = use_cyclic_doy
        self.use_route_frequency = use_route_frequency
        self.feature_names_: list[str] = []

    def fit(self, X: pd.DataFrame, y: np.ndarray | None = None) -> Self:
        """Stateless fit; records deterministic output feature names."""
        transformed = self.transform(X.iloc[:2].copy())
        self.feature_names_ = list(transformed.columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Compute engineered model matrix from preprocessed DataFrame."""
        df = X
        out = pd.DataFrame(index=df.index)

        # Core haul distance & nonlinear linehaul economics
        dist = pd.to_numeric(df["distance"], errors="coerce").astype(float).clip(lower=1.0)
        out["distance"] = dist
        out["log_distance"] = np.log(dist)
        out["sqrt_distance"] = np.sqrt(dist)
        out["inv_distance"] = 1.0 / dist

        # Weight & missingness flags
        weight = df["weight_clean"].astype(float)
        out["weight"] = weight
        out["weight_missing"] = df["weight_missing"].astype(float)
        out["weight_was_negative"] = df["weight_was_negative"].astype(float)
        out["weight_per_mile"] = weight / dist
        out["dist_x_weight"] = dist * weight

        # Market index & interaction with distance
        mkt = df["market_index_clean"].astype(float)
        out["market_index"] = mkt
        out["market_index_missing"] = df["market_index_missing"].astype(float)
        out["mkt_x_log_dist"] = mkt * out["log_distance"]

        # Equipment one-hot & interactions
        eq = df["equipment"].astype(str)
        out["eq_dry_van"] = (eq == "Dry Van").astype(float)
        out["eq_flatbed"] = (eq == "Flatbed").astype(float)
        out["eq_reefer"] = (eq == "Reefer").astype(float)
        out["dist_x_reefer"] = dist * out["eq_reefer"]
        out["dist_x_flatbed"] = dist * out["eq_flatbed"]
        out["weight_x_reefer"] = weight * out["eq_reefer"]
        out["weight_x_flatbed"] = weight * out["eq_flatbed"]

        # Geography & route geometry (generalizes to unseen cities via coordinates)
        p_lat = df["pickup_lat"].astype(float).to_numpy()
        p_lon = df["pickup_lon"].astype(float).to_numpy()
        d_lat = df["delivery_lat"].astype(float).to_numpy()
        d_lon = df["delivery_lon"].astype(float).to_numpy()

        out["pickup_lat"] = p_lat
        out["pickup_lon"] = p_lon
        out["delivery_lat"] = d_lat
        out["delivery_lon"] = d_lon
        out["delta_lat"] = d_lat - p_lat
        out["delta_lon"] = d_lon - p_lon
        out["abs_delta_lat"] = np.abs(out["delta_lat"])
        out["abs_delta_lon"] = np.abs(out["delta_lon"])
        out["mid_lat"] = 0.5 * (p_lat + d_lat)
        out["mid_lon"] = 0.5 * (p_lon + d_lon)

        hav = haversine_miles(p_lat, p_lon, d_lat, d_lon)
        out["haversine_miles"] = hav
        out["circuity"] = dist.to_numpy() / np.clip(hav, 1.0, None)

        brng = initial_bearing_rad(p_lat, p_lon, d_lat, d_lon)
        out["bearing_sin"] = np.sin(brng)
        out["bearing_cos"] = np.cos(brng)

        if self.use_route_frequency:
            out["route_freq"] = df["route_freq"].astype(float)
            out["pickup_freq"] = df["pickup_freq"].astype(float)
            out["delivery_freq"] = df["delivery_freq"].astype(float)

        # Calendar & cyclic temporal features
        dt = pd.to_datetime(df["date"])
        dow = dt.dt.dayofweek.astype(float)
        dom = dt.dt.day.astype(float)
        doy = dt.dt.dayofyear.astype(float)
        woy = dt.dt.isocalendar().week.astype(float)

        out["dow"] = dow
        out["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
        out["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
        out["is_weekend"] = (dow >= 5).astype(float)
        out["dom"] = dom
        out["dom_sin"] = np.sin(2.0 * np.pi * (dom - 1.0) / 31.0)
        out["dom_cos"] = np.cos(2.0 * np.pi * (dom - 1.0) / 31.0)
        out["woy_sin"] = np.sin(2.0 * np.pi * woy / 52.0)
        out["woy_cos"] = np.cos(2.0 * np.pi * woy / 52.0)

        if self.use_cyclic_doy:
            out["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
            out["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25)
            out["doy_sin2"] = np.sin(4.0 * np.pi * doy / 365.25)
            out["doy_cos2"] = np.cos(4.0 * np.pi * doy / 365.25)

        return out
