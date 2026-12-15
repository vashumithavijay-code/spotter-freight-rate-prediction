"""Automated QA and ML pipeline tests."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.data_validation import inspect_dataframe
from src.feature_engineering import FreightFeatureEngineer
from src.preprocessing import FreightPreprocessor
from src.train import HybridFreightModel, _fit_hybrid
from src.utils import get_project_root, load_config, resolve_path


ROOT = get_project_root()


@pytest.fixture(scope="module")
def cfg() -> dict:
    return load_config()


@pytest.fixture(scope="module")
def sample_train_df(cfg: dict) -> pd.DataFrame:
    df = pd.read_csv(resolve_path(cfg["paths"]["train_data"]))
    return df.iloc[:1500].copy()


def test_dataset_loading_and_schema(cfg: dict) -> None:
    train_df = pd.read_csv(resolve_path(cfg["paths"]["train_data"]))
    val_df = pd.read_csv(resolve_path(cfg["paths"]["validation_data"]))
    dec_df = pd.read_csv(resolve_path(cfg["paths"]["december_inputs"]))

    dq_tr = inspect_dataframe(train_df, "train_test.csv", is_train=True)
    dq_va = inspect_dataframe(val_df, "validation.csv", is_train=False)
    dq_dec = inspect_dataframe(dec_df, "december_chart_inputs.csv", is_train=False)

    assert dq_tr.rows == 48_000
    assert dq_va.rows == 12_000
    assert dq_dec.rows == 31
    assert dq_tr.duplicate_load_ids == 0
    assert dq_va.duplicate_load_ids == 0


def test_missing_value_and_negative_weight_handling(sample_train_df: pd.DataFrame) -> None:
    prep = FreightPreprocessor().fit(sample_train_df)
    probe = sample_train_df.iloc[:10].copy()
    probe.loc[probe.index[0], "weight"] = -25000.0
    probe.loc[probe.index[1], "weight"] = np.nan
    probe.loc[probe.index[2], "market_index"] = np.nan
    # Also simulate missing lat/lon and market_index column (like december inputs)
    probe_no_coords = probe.drop(columns=["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "market_index"])

    transformed = prep.transform(probe)
    assert transformed["weight_clean"].iloc[0] == 25000.0
    assert transformed["weight_was_negative"].iloc[0] == 1.0
    assert transformed["weight_missing"].iloc[1] == 1.0
    assert np.isfinite(transformed["weight_clean"]).all()
    assert np.isfinite(transformed["market_index_clean"]).all()

    transformed_dec_like = prep.transform(probe_no_coords)
    assert np.isfinite(transformed_dec_like["pickup_lat"]).all()
    assert np.isfinite(transformed_dec_like["market_index_clean"]).all()


def test_feature_engineering_excludes_leakage_and_handles_unseen_city(sample_train_df: pd.DataFrame) -> None:
    prep = FreightPreprocessor().fit(sample_train_df)
    clean_tr = prep.transform(sample_train_df)
    fe = FreightFeatureEngineer(use_cyclic_doy=True, use_route_frequency=True).fit(clean_tr)
    X_tr = fe.transform(clean_tr)

    assert "quote_signal" not in X_tr.columns
    assert "load_id" not in X_tr.columns
    assert "posted_rate" not in X_tr.columns
    assert not X_tr.isna().any().any()

    unseen_row = sample_train_df.iloc[:2].copy()
    unseen_row["pickup"] = "UnseenTestCity"
    unseen_row["delivery"] = "AnotherUnseenCity"
    X_unseen = fe.transform(prep.transform(unseen_row))
    assert X_unseen["route_freq"].eq(0.0).all()
    assert np.isfinite(X_unseen.to_numpy()).all()


def test_model_training_serialization_and_reproducibility(cfg: dict, sample_train_df: pd.DataFrame, tmp_path: Path) -> None:
    m1 = _fit_hybrid(sample_train_df, cfg, lgb_n_estimators=40)
    m2 = _fit_hybrid(sample_train_df, cfg, lgb_n_estimators=40)

    artifact = tmp_path / "model.joblib"
    joblib.dump(m1, artifact)
    loaded: HybridFreightModel = joblib.load(artifact)

    probe = sample_train_df.iloc[:25].drop(columns=["posted_rate"]).copy()
    p1 = m1.predict(probe)
    p2 = m2.predict(probe)
    p_loaded = loaded.predict(probe)

    assert np.allclose(p1, p2)
    assert np.allclose(p1, p_loaded)
    assert (p_loaded > 0).all()
    assert np.isfinite(p_loaded).all()


def test_validation_predictions_integrity(cfg: dict) -> None:
    val_df = pd.read_csv(resolve_path(cfg["paths"]["validation_data"]))
    tmpl_df = pd.read_csv(resolve_path(cfg["paths"]["validation_template"]))
    pred_df = pd.read_csv(resolve_path(cfg["paths"]["validation_predictions"]))

    assert list(pred_df.columns) == ["load_id", "predicted_rate"]
    assert len(pred_df) == 12_000
    assert pred_df["load_id"].equals(tmpl_df["load_id"])
    assert set(pred_df["load_id"]) == set(val_df["load_id"])
    assert not pred_df["predicted_rate"].isna().any()
    assert np.isfinite(pred_df["predicted_rate"]).all()
    assert (pred_df["predicted_rate"] > 0).all()


def test_december_predictions_and_scorer_outputs(cfg: dict) -> None:
    dec_df = pd.read_csv(resolve_path(cfg["paths"]["december_inputs"]))
    expected_cols = ["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"]
    assert list(dec_df.columns) == expected_cols
    assert len(dec_df) == 31
    assert dec_df["pickup"].eq("Lexington").all()
    assert dec_df["delivery"].eq("Fort Wayne").all()
    assert dec_df["distance"].eq(360).all()
    assert dec_df["equipment"].eq("Dry Van").all()
    assert dec_df["weight"].eq(32000).all()
    assert not dec_df["predicted_rate"].isna().any()
    assert (dec_df["predicted_rate"] > 0).all()

    chart_path = resolve_path(cfg["paths"]["scorer_results_dir"]) / "candidate_december.png"
    assert chart_path.is_file() and chart_path.stat().st_size > 10_000

    metrics_path = resolve_path(cfg["paths"]["metrics_summary"])
    assert metrics_path.is_file()
    summary = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert summary["chronological_split"]["full_retrain_rows"] == 48_000


def test_official_scorer_cli(cfg: dict) -> None:
    cmd = [
        sys.executable,
        str(ROOT / "score.py"),
        "--predictions",
        str(resolve_path(cfg["paths"]["validation_predictions"])),
        "--december-predictions",
        str(resolve_path(cfg["paths"]["december_inputs"])),
        "--output-dir",
        str(resolve_path(cfg["paths"]["scorer_results_dir"])),
    ]
    res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert "Validated 12,000 final predictions." in res.stdout
    assert "Validated 31 fixed December predictions." in res.stdout
