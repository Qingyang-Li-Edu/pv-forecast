"""Pipeline test helpers."""

from __future__ import annotations

from pathlib import Path
import json
import logging
import os

import numpy as np
import pandas as pd
import pytest

from solar_power_forecast.configs import PipelineConfig
from solar_power_forecast.pipeline import PVForecastPipeline
from solar_power_forecast.inference import (
    OnlineInferenceRequest,
    OnlineInferenceTask,
    run_online_inference,
)
from solar_power_forecast.inference.model_manifest import load_model_manifest

logger = logging.getLogger(__name__)

PREDICTION_PARITY_TOLERANCE = 1e-6
ROOT = Path(__file__).resolve().parents[2]
SITES = ("hangyan", "stanford")
SCALES = ("single_point", "ultra_short", "day_ahead", "short_term", "medium_term")
_RESULT_CACHE = {}


def run_pipeline_case(site: str, scale: str):
    key = (site, scale)
    if key in _RESULT_CACHE:
        return _RESULT_CACHE[key]

    config = PipelineConfig.from_yaml(ROOT / "configs" / f"{site}_{scale}.yaml")
    if not Path(config.data.path).exists():
        if "SOLAR_DATA_ROOT" in os.environ:
            pytest.fail(f"Training dataset unavailable: {config.data.path}")
        pytest.skip("Set SOLAR_DATA_ROOT to run pipeline integration tests")
    result = PVForecastPipeline(config).run()

    # --- offline artifact assertions ---
    assert result.output_dir == Path("outputs") / "lightgbm" / scale / site
    assert result.model_path is not None and result.model_path.exists()
    assert result.manifest_path is not None and result.manifest_path.exists()
    assert result.forecast_csv_path is not None and result.forecast_csv_path.exists()
    assert result.forecast_parquet_path is not None and result.forecast_parquet_path.exists()
    assert result.metrics_path is not None and result.metrics_path.exists()
    assert result.output_dir.joinpath("logs", "train.log").exists()

    metrics = json.loads(result.metrics_path.read_text(encoding="utf-8"))
    assert {"model", "smart_persistence"}.issubset(metrics)

    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest["prediction_length"] == len(manifest["horizon_minutes"])
    widths = [
        float(manifest["interval_offsets"][str(int(horizon))])
        for horizon in manifest["horizon_minutes"]
        if str(int(horizon)) in manifest["interval_offsets"]
    ]
    assert all(b >= a for a, b in zip(widths, widths[1:]))

    forecast = pd.read_parquet(result.forecast_parquet_path)
    assert not forecast.empty
    assert {
        "issue_time",
        "target_time",
        "horizon_min",
        "target",
        "pred_power",
        "baseline_smart_persistence",
    }.issubset(forecast.columns)
    assert (forecast["pred_power"] >= 0).all()

    # --- online/offline prediction parity ---
    _check_prediction_parity(result, config)

    _RESULT_CACHE[key] = result
    return result


def _check_prediction_parity(result, config: PipelineConfig) -> None:
    """Construct request from offline features, run online inference, assert pred_power matches."""
    model_dir = result.output_dir / "model"
    manifest = load_model_manifest(model_dir)
    forecast = result.forecast.copy()

    forecast["issue_time"] = pd.to_datetime(forecast["issue_time"])
    forecast["target_time"] = pd.to_datetime(forecast["target_time"])
    forecast["horizon_min"] = forecast["horizon_min"].astype(int)

    test_df = forecast[forecast["split"] == "test"] if "split" in forecast.columns else forecast
    required_horizons = set(manifest.horizon_minutes)

    window = None
    for _, group in test_df.groupby("issue_time", sort=True):
        if len(group) == manifest.prediction_length and set(group["horizon_min"]) == required_horizons:
            window = group.copy()
            break
    assert window is not None, f"No complete test window for parity check ({config.site_name}/{config.scale.name})"

    features = pd.read_csv(config.data.path)
    features["issue_time"] = pd.to_datetime(features["issue_time"])
    features["target_time"] = pd.to_datetime(features["target_time"])
    features["horizon_min"] = features["horizon_min"].astype(int)

    key_cols = ["issue_time", "target_time", "horizon_min"]
    feature_rows = window[key_cols].merge(features, on=key_cols, how="left")

    req_cols = list(dict.fromkeys(key_cols + list(manifest.required_feature_columns)))
    feature_rows = feature_rows[[c for c in req_cols if c in feature_rows.columns]]

    request = OnlineInferenceRequest(
        request_id=f"parity_{config.site_name}_{config.scale.name}",
        plant_id=config.data.plant_id or config.site_name,
        task=OnlineInferenceTask(
            prediction_length=manifest.prediction_length,
            forecast_scale=manifest.scale_name,
            freq=manifest.freq,
        ),
        history_features=_frame_to_request_records(feature_rows),
    )

    response = run_online_inference(request, model_path=model_dir)
    online = pd.DataFrame(response.forecast)
    online["horizon_min"] = online["horizon_min"].astype(int)
    online = online.sort_values("horizon_min").reset_index(drop=True)
    offline = window.sort_values("horizon_min").reset_index(drop=True)

    online_pred = online["pred_power"].to_numpy(float)
    offline_pred = offline["pred_power"].to_numpy(float)
    assert len(online_pred) == len(offline_pred) == manifest.prediction_length

    max_diff = float(np.max(np.abs(online_pred - offline_pred)))
    assert max_diff < PREDICTION_PARITY_TOLERANCE, (
        f"Prediction parity failed ({config.site_name}/{config.scale.name}): "
        f"max_abs_diff={max_diff:.2e} > tolerance={PREDICTION_PARITY_TOLERANCE:.0e}"
    )
    logger.info(
        "prediction_parity site=%s scale=%s rows=%d max_diff=%.2e",
        config.site_name, config.scale.name, len(online_pred), max_diff,
    )


def _frame_to_request_records(frame: pd.DataFrame) -> list[dict[str, object]]:
    records = []
    for rec in frame.to_dict("records"):
        row = {}
        for k, v in rec.items():
            if isinstance(v, pd.Timestamp):
                row[k] = v.isoformat()
            elif isinstance(v, np.integer):
                row[k] = int(v)
            elif isinstance(v, np.floating):
                row[k] = float(v)
            elif isinstance(v, np.bool_):
                row[k] = bool(v)
            else:
                row[k] = v
        records.append(row)
    return records
