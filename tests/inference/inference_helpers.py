"""Shared inference test helpers."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from time import perf_counter

import pytest

from solar_power_forecast.inference import (
    OnlineInferenceResponse,
    load_online_inference_request,
    run_online_inference_from_json,
)

logger = logging.getLogger(__name__)


ROOT = Path(__file__).resolve().parents[2]
REQUEST_INPUT_DIR = ROOT / "inputs" / "request"
INFERENCE_OUTPUT_DIR = ROOT / "outputs" / "inference"

SITES = ("hangyan", "stanford")
SCALES = ("single_point", "ultra_short", "day_ahead", "short_term", "medium_term")


def model_path_for(site: str, scale: str) -> Path:
    return ROOT / "outputs" / "lightgbm" / scale / site / "model"


def request_path_for(site: str, scale: str) -> Path:
    return REQUEST_INPUT_DIR / f"{site}_{scale}_request.json"


def response_path_for(site: str, scale: str) -> Path:
    return INFERENCE_OUTPUT_DIR / f"{site}_{scale}_response.json"


def run_request_json_inference_case(site: str, scale: str) -> None:
    """Load request JSON -> run online inference -> validate response."""
    mp = model_path_for(site, scale)
    rp = request_path_for(site, scale)

    if not mp.exists():
        pytest.skip(f"Saved model not available: {mp}")
    if not rp.exists():
        pytest.skip(f"Request JSON not available: {rp}")

    total_started = perf_counter()
    request = load_online_inference_request(rp)

    resp_path = response_path_for(site, scale)
    response = run_online_inference_from_json(rp, model_path=mp, output_path=resp_path)
    total_seconds = perf_counter() - total_started

    logger.info(
        "online_inference_timing site=%s scale=%s total_seconds=%.6f rows=%s",
        site,
        scale,
        total_seconds,
        len(response.forecast),
    )
    _assert_inference_response(request, response)
    _assert_response_json(resp_path, response)


def _assert_inference_response(request, response: OnlineInferenceResponse) -> None:
    """Assert the in-memory response matches the request contract."""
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
    """Assert the serialized response JSON matches the protocol."""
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


