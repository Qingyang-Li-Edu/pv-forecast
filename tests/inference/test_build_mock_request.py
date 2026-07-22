"""Build mock request tests for every site x scale combination."""

import json
import os
from pathlib import Path

import pytest

from solar_power_forecast.configs import PipelineConfig
from solar_power_forecast.inference import load_online_inference_request
from solar_power_forecast.utils.build_mock_request_from_csv import build_and_save_mock_request
from tests.inference.inference_helpers import (
    ROOT,
    SCALES,
    SITES,
    model_path_for,
    request_path_for,
)


@pytest.mark.parametrize("scale", SCALES)
@pytest.mark.parametrize("site", SITES)
def test_build_mock_request(site: str, scale: str):
    config_path = ROOT / "configs" / f"{site}_{scale}.yaml"
    mp = model_path_for(site, scale)

    if not config_path.exists():
        pytest.skip(f"Config not available: {config_path}")
    if not mp.exists():
        pytest.skip(f"Saved model not available: {mp}")
    feature_path = PipelineConfig.from_yaml(config_path).data.path
    if not Path(feature_path).exists():
        if "SOLAR_DATA_ROOT" in os.environ:
            pytest.fail(f"Training dataset unavailable: {feature_path}")
        pytest.skip("Set SOLAR_DATA_ROOT to build mock requests from training features")

    output_path = request_path_for(site, scale)
    request_path = build_and_save_mock_request(
        config_path=config_path,
        model_path=mp,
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
