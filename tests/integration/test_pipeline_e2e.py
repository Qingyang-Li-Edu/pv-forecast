"""End-to-end training, request building, and inference tests."""

from __future__ import annotations

import importlib
import json
import logging
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import pytest

from solar_power_forecast.configs import PipelineConfig
from solar_power_forecast.inference import (
    OnlineInferenceResponse,
    OnlineInferenceRequest,
    OnlineInferenceTask,
    load_online_inference_request,
    run_online_inference,
    run_online_inference_from_json,
)
from solar_power_forecast.inference.model_manifest import load_model_manifest
from solar_power_forecast.pipeline import PVForecastPipeline
from solar_power_forecast.utils.build_mock_request_from_csv import build_and_save_mock_request
from scripts.validate_artifacts import validate_baseline
from tests.conftest import SCALES, SITES

logger = logging.getLogger(__name__)

PREDICTION_PARITY_TOLERANCE = 1e-6
ROOT = Path(__file__).resolve().parents[2]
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


def model_path_for(site: str, scale: str) -> Path:
    return ROOT / "outputs" / "lightgbm" / scale / site / "model"


def request_path_for(site: str, scale: str) -> Path:
    return ROOT / "inputs" / "request" / f"{site}_{scale}_request.json"


def response_path_for(site: str, scale: str) -> Path:
    return ROOT / "outputs" / "inference" / f"{site}_{scale}_response.json"


def run_request_json_inference_case(site: str, scale: str) -> None:
    model_path = model_path_for(site, scale)
    request_path = request_path_for(site, scale)

    if not model_path.exists():
        pytest.skip(f"Saved model not available: {model_path}")
    if not request_path.exists():
        pytest.skip(f"Request JSON not available: {request_path}")

    total_started = perf_counter()
    request = load_online_inference_request(request_path)
    output_path = response_path_for(site, scale)
    response = run_online_inference_from_json(
        request_path,
        model_path=model_path,
        output_path=output_path,
    )
    total_seconds = perf_counter() - total_started

    logger.info(
        "online_inference_timing site=%s scale=%s total_seconds=%.6f rows=%s",
        site,
        scale,
        total_seconds,
        len(response.forecast),
    )
    _assert_inference_response(request, response)
    _assert_response_json(output_path, response)


def _assert_inference_response(request, response: OnlineInferenceResponse) -> None:
    assert response.model_type == "lightgbm"
    assert response.prediction_length == request.task.prediction_length
    assert response.freq == request.task.freq
    assert response.request_id == request.request_id
    assert len(response.forecast) == request.task.prediction_length

    first = response.forecast[0]
    assert "pred_power" in first
    assert first["pred_power"] >= 0

    first_feature = request.history_features[0]
    assert "issue_time" in first_feature
    assert "target_time" in first_feature
    assert "horizon_min" in first_feature


def _assert_response_json(path: Path, response: OnlineInferenceResponse) -> None:
    assert path.exists()
    values = json.loads(path.read_text(encoding="utf-8"))
    assert values["code"] == 0
    assert values["request_id"] == response.request_id
    assert values["response_id"] == response.response_id
    assert values["task_status"] == "COMPLETED"
    assert values["plant_id"] == response.plant_id
    assert values["model"]["model_type"] == response.model_type
    assert values["model"]["model_name"] == response.model_name
    assert values["model"]["model_version"] == response.model_version
    assert values["task"]["task_type"] == "pv_power_forecast"
    assert values["task"]["forecast_type"] == response.forecast_type
    assert values["task"]["forecast_scale"] == response.forecast_scale
    assert values["task"]["prediction_length"] == response.prediction_length
    assert values["task"]["freq"] == response.freq
    assert isinstance(values["summary"]["model_inference_time_ms"], float)
    assert values["summary"]["model_inference_time_ms"] >= 0
    assert len(values["results"]) == len(response.forecast)


CASES = [(site, scale) for site in SITES for scale in SCALES]


@pytest.mark.parametrize(
    "site,scale",
    CASES,
    ids=[f"{site}_{scale}" for site, scale in CASES],
)
def test_lightgbm_pipeline_e2e(site: str, scale: str):
    run_pipeline_case(site, scale)


@pytest.mark.parametrize("scale", SCALES)
@pytest.mark.parametrize("site", SITES)
def test_build_mock_request(site: str, scale: str):
    config_path = ROOT / "configs" / f"{site}_{scale}.yaml"
    model_path = model_path_for(site, scale)

    if not config_path.exists():
        pytest.skip(f"Config not available: {config_path}")
    if not model_path.exists():
        pytest.skip(f"Saved model not available: {model_path}")
    feature_path = PipelineConfig.from_yaml(config_path).data.path
    if not Path(feature_path).exists():
        if "SOLAR_DATA_ROOT" in os.environ:
            pytest.fail(f"Training dataset unavailable: {feature_path}")
        pytest.skip("Set SOLAR_DATA_ROOT to build mock requests from training features")

    output_path = request_path_for(site, scale)
    request_path = build_and_save_mock_request(
        config_path=config_path,
        model_path=model_path,
        output_path=output_path,
    )

    assert request_path == output_path
    assert request_path.exists()

    values = json.loads(request_path.read_text(encoding="utf-8"))
    assert values["task"]["task_type"] == "pv_power_forecast"
    assert values["task"]["forecast_type"] == "point"
    assert values["task"]["forecast_scale"] == scale
    assert values["request_id"]
    assert values["request_time"]
    assert values["plant_id"] == site
    assert len(values["history_features"]) == values["task"]["prediction_length"]
    assert "issue_time" in values["history_features"][0]
    assert "target_time" in values["history_features"][0]
    assert "horizon_min" in values["history_features"][0]
    assert values["trace"]["schema_version"] == "pv_power_forecast.v1"

    request = load_online_inference_request(request_path)
    assert request.plant_id == site
    assert request.task.forecast_scale == scale


@pytest.mark.parametrize("scale", SCALES)
@pytest.mark.parametrize("site", SITES)
def test_online_inference(site: str, scale: str):
    run_request_json_inference_case(site, scale)


def test_pipeline_code_is_orchestration_only():
    pipeline_text = (ROOT / "src/solar_power_forecast/pipeline/forecast_pipeline.py").read_text(
        encoding="utf-8"
    )
    forbidden = (
        "build_day_ahead_dataset",
        "build_medium_term_dataset",
        "build_dataset(",
        "baseline/reports",
        ".pkl",
        "LGBMRegressor",
        "fit_group_model",
        "StandardScaler",
        "joblib",
    )
    for token in forbidden:
        assert token not in pipeline_text


def test_baseline_artifact_structure_is_portable():
    report = validate_baseline(ROOT)
    assert report["ok"], report


def test_package_imports():
    for module in [
        "solar_power_forecast",
        "solar_power_forecast.configs",
        "solar_power_forecast.pipeline",
        "solar_power_forecast.inference",
        "solar_power_forecast.models",
        "solar_power_forecast.features",
    ]:
        importlib.import_module(module)
