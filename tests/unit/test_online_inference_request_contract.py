from __future__ import annotations

from dataclasses import replace

import pandas as pd
import pytest

from solar_power_forecast.inference.model_package_manifest import ModelManifest
from solar_power_forecast.inference.online_inference import (
    OnlineInferenceRequest,
    OnlineInferenceTask,
    online_inference_request_from_dict,
    validate_model_compatibility,
)


def _manifest() -> ModelManifest:
    return ModelManifest(
        model_name="test_model",
        model_type="lightgbm",
        architecture="single_model",
        site_name="test_site",
        scale_name="ultra_short",
        plant_id="plant-a",
        prediction_length=2,
        horizon_minutes=[15, 30],
        freq="15min",
        capacity_kw=100.0,
        csi_clip_max=1.25,
        pred_csi_clip_max=1.25,
        gate_threshold_kw=0.5,
        required_feature_columns=["signal"],
        required_request_columns=["issue_time", "target_time", "horizon_min", "signal"],
        model_files={},
    )


def _valid_request() -> OnlineInferenceRequest:
    issue_time = pd.Timestamp("2026-07-29 08:00:00")
    return OnlineInferenceRequest(
        plant_id="plant-a",
        task=OnlineInferenceTask(
            forecast_scale="ultra_short",
            prediction_length=2,
            freq="15min",
        ),
        history_features=[
            {
                "issue_time": issue_time,
                "target_time": issue_time + pd.Timedelta(minutes=horizon),
                "horizon_min": horizon,
                "signal": float(horizon),
            }
            for horizon in (15, 30)
        ],
    )


def test_model_compatibility_rejects_plant_id_mismatch() -> None:
    request = replace(_valid_request(), plant_id="plant-b")

    with pytest.raises(ValueError, match="plant_id mismatch"):
        validate_model_compatibility(request, _manifest())


def test_model_compatibility_rejects_forecast_scale_mismatch() -> None:
    request = _valid_request()
    request = replace(
        request,
        task=replace(request.task, forecast_scale="short_term"),
    )

    with pytest.raises(ValueError, match="forecast_scale mismatch"):
        validate_model_compatibility(request, _manifest())


def test_model_compatibility_allows_omitted_forecast_scale() -> None:
    valid = _valid_request()
    request = online_inference_request_from_dict(
        {
            "plant_id": valid.plant_id,
            "task": {
                "prediction_length": valid.task.prediction_length,
                "freq": valid.task.freq,
            },
            "history_features": valid.history_features,
        }
    )

    assert request.task.forecast_scale is None
    validate_model_compatibility(request, _manifest())


def test_model_compatibility_allows_empty_forecast_scale() -> None:
    request = _valid_request()
    request = replace(request, task=replace(request.task, forecast_scale=""))

    validate_model_compatibility(request, _manifest())


def test_request_parser_rejects_fractional_prediction_length() -> None:
    valid = _valid_request()

    with pytest.raises(ValueError, match=r"prediction_length must be a positive integer"):
        online_inference_request_from_dict(
            {
                "plant_id": valid.plant_id,
                "task": {
                    "prediction_length": 2.9,
                    "freq": valid.task.freq,
                },
                "history_features": valid.history_features,
            }
        )


def test_model_compatibility_rejects_history_row_count_mismatch() -> None:
    request = _valid_request()
    request = replace(request, history_features=request.history_features[:1])

    with pytest.raises(ValueError, match="history_features row count mismatch"):
        validate_model_compatibility(request, _manifest())


def test_model_compatibility_requires_complete_unique_manifest_horizons() -> None:
    request = _valid_request()
    rows = [dict(row) for row in request.history_features]
    rows[1]["issue_time"] = rows[1]["issue_time"] + pd.Timedelta(minutes=1)
    rows[1]["horizon_min"] = 15
    rows[1]["target_time"] = rows[1]["issue_time"] + pd.Timedelta(minutes=15)
    request = replace(request, history_features=rows)

    with pytest.raises(ValueError, match="horizon_minutes mismatch"):
        validate_model_compatibility(request, _manifest())


def test_model_compatibility_reports_duplicate_request_horizons() -> None:
    request = _valid_request()
    rows = [dict(row) for row in request.history_features]
    rows[1]["issue_time"] = rows[1]["issue_time"] + pd.Timedelta(minutes=1)
    rows[1]["horizon_min"] = 15
    rows[1]["target_time"] = rows[1]["issue_time"] + pd.Timedelta(minutes=15)
    request = replace(request, history_features=rows)

    with pytest.raises(ValueError, match=r"request horizon_min.*duplicates.*rows=2"):
        validate_model_compatibility(request, _manifest())


@pytest.mark.parametrize(
    "invalid_horizon",
    [0, -1, 15.5, float("inf"), float("nan"), "not-a-number"],
)
def test_model_compatibility_rejects_invalid_request_horizon_values(
    invalid_horizon: object,
) -> None:
    request = _valid_request()
    rows = [dict(row) for row in request.history_features]
    rows[0]["horizon_min"] = invalid_horizon
    request = replace(request, history_features=rows)

    with pytest.raises(ValueError, match=r"invalid horizon_min.*rows=1"):
        validate_model_compatibility(request, _manifest())


@pytest.mark.parametrize(
    "invalid_horizon",
    [0, -1, 15.5, float("inf"), float("nan"), "not-a-number"],
)
def test_model_compatibility_rejects_invalid_manifest_horizon_values(
    invalid_horizon: object,
) -> None:
    manifest = replace(_manifest(), horizon_minutes=[invalid_horizon, 30])

    with pytest.raises(ValueError, match=r"manifest.*invalid horizon_minutes.*count=1"):
        validate_model_compatibility(_valid_request(), manifest)


def test_model_compatibility_reports_duplicate_manifest_horizons() -> None:
    manifest = replace(_manifest(), horizon_minutes=[15, 15])

    with pytest.raises(ValueError, match=r"manifest horizon_minutes.*duplicates.*values=2"):
        validate_model_compatibility(_valid_request(), manifest)


def test_model_compatibility_rejects_target_time_horizon_mismatch() -> None:
    request = _valid_request()
    rows = [dict(row) for row in request.history_features]
    rows[0]["target_time"] = rows[0]["issue_time"] + pd.Timedelta(minutes=30)
    request = replace(request, history_features=rows)

    with pytest.raises(ValueError, match=r"time contract failed rows=1"):
        validate_model_compatibility(request, _manifest())


def test_model_compatibility_rejects_ten_millisecond_time_mismatch() -> None:
    request = _valid_request()
    rows = [dict(row) for row in request.history_features]
    rows[1]["target_time"] = rows[1]["target_time"] + pd.Timedelta(milliseconds=10)
    request = replace(request, history_features=rows)

    with pytest.raises(ValueError, match=r"time contract failed rows=1"):
        validate_model_compatibility(request, _manifest())


def test_model_compatibility_rejects_duplicate_request_keys() -> None:
    request = _valid_request()
    duplicated_row = dict(request.history_features[0])
    request = replace(request, history_features=[duplicated_row, dict(duplicated_row)])

    with pytest.raises(ValueError, match=r"duplicate.*rows=2"):
        validate_model_compatibility(request, _manifest())
