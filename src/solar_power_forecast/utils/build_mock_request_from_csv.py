"""Build online inference mock request JSON from PV forecast feature data."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, uuid5

import pandas as pd

from solar_power_forecast.configs import PipelineConfig
from solar_power_forecast.inference.model_manifest import load_model_manifest


def build_mock_request(
    config_path: str | Path,
    model_path: str | Path,
    prediction_length: int | None = None,
    freq: str | None = None,
) -> dict[str, Any]:
    """Build a mock online inference request from the model manifest and config.

    Loads the feature parquet specified in the config, selects one complete
    test-split ``issue_time`` window matching `prediction_length`, and wraps it
    in an OnlineInferenceRequest-compatible dict with ``history_features``.
    """
    config = PipelineConfig.from_yaml(config_path)
    manifest = load_model_manifest(model_path)

    prediction_length = prediction_length or manifest.prediction_length
    freq = freq or manifest.freq
    plant_id = manifest.plant_id or config.data.plant_id or config.site_name

    feature_path = Path(config.data.path)
    if not feature_path.exists():
        raise FileNotFoundError(f"Feature dataset not found: {feature_path}")

    frame = pd.read_csv(feature_path)
    frame = _candidate_request_frame(frame, config)
    if len(frame) < prediction_length:
        raise ValueError(
            f"Feature dataset has {len(frame)} rows, need at least {prediction_length}"
        )

    request_frame = _select_complete_issue_window(frame, manifest, prediction_length)

    # Filter to manifest-required columns plus structural columns
    structural_cols = ["issue_time", "target_time", "horizon_min"]
    keep_cols = list(dict.fromkeys(structural_cols + manifest.required_feature_columns))
    available = [col for col in keep_cols if col in request_frame.columns]
    request_frame = request_frame[available]

    history_features = _frame_to_records(request_frame)

    request_id = _request_id(
        config_path=config_path,
        model_path=model_path,
        plant_id=plant_id,
        prediction_length=prediction_length,
        freq=freq,
    )

    return {
        "request_id": request_id,
        "request_time": datetime.now(timezone.utc).isoformat(),
        "plant_id": plant_id,
        "task": {
            "task_type": "pv_power_forecast",
            "forecast_type": "point",
            "forecast_scale": manifest.scale_name or config.scale.name,
            "prediction_length": prediction_length,
            "freq": freq,
        },
        "history_features": history_features,
        "forecast_options": {},
        "trace": {
            "source_system": "solar_power_forecast_mock",
            "trace_id": request_id,
            "parent_trace_id": None,
            "feature_version": manifest.scale_name or config.scale.name,
            "schema_version": "pv_power_forecast.v1",
        },
    }


def build_and_save_mock_request(
    config_path: str | Path,
    model_path: str | Path,
    output_path: str | Path,
    prediction_length: int | None = None,
    freq: str | None = None,
) -> Path:
    """Build and save a mock online inference request JSON."""
    request = build_mock_request(
        config_path=config_path,
        model_path=model_path,
        prediction_length=prediction_length,
        freq=freq,
    )
    return save_prediction_request_json(request, output_path)


def save_prediction_request_json(
    request: Any,
    path: str | Path,
) -> Path:
    """Save an online inference request as JSON."""
    request_path = Path(path)
    request_path.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(request) if is_dataclass(request) else request
    request_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    return request_path


def _candidate_request_frame(frame: pd.DataFrame, config: PipelineConfig) -> pd.DataFrame:
    if "split" in frame.columns and config.evaluation.test_splits:
        frame = frame.loc[frame["split"].isin(config.evaluation.test_splits)].copy()
    else:
        frame = frame.copy()
    frame["issue_time"] = pd.to_datetime(frame["issue_time"])
    frame["target_time"] = pd.to_datetime(frame["target_time"])
    frame["horizon_min"] = frame["horizon_min"].astype(int)
    return frame


def _select_complete_issue_window(
    frame: pd.DataFrame,
    manifest,
    prediction_length: int,
) -> pd.DataFrame:
    expected_horizons = {int(horizon) for horizon in manifest.horizon_minutes}
    grouped = frame.groupby("issue_time", sort=True)
    complete_issue_times: list[pd.Timestamp] = []
    for issue_time, group in grouped:
        horizons = set(group["horizon_min"].astype(int))
        has_generation = bool(group["is_generation_time"].astype(bool).any()) if "is_generation_time" in group else True
        if len(group) == prediction_length and horizons == expected_horizons and has_generation:
            complete_issue_times.append(pd.Timestamp(issue_time))
    if not complete_issue_times:
        raise ValueError(
            "Cannot build mock request: no complete test issue_time window "
            f"with prediction_length={prediction_length} and horizons={sorted(expected_horizons)}"
        )
    selected_issue_time = complete_issue_times[len(complete_issue_times) // 2]
    return (
        frame.loc[frame["issue_time"] == selected_issue_time]
        .sort_values(["target_time", "horizon_min"])
        .reset_index(drop=True)
    )


def _frame_to_records(frame: pd.DataFrame) -> list[dict[str, object]]:
    """Convert DataFrame to list of dicts with ISO timestamps."""
    records = []
    for record in frame.to_dict("records"):
        records.append(
            {
                key: value.isoformat() if isinstance(value, pd.Timestamp) else value
                for key, value in record.items()
            }
        )
    return records


def _request_id(
    config_path: str | Path,
    model_path: str | Path,
    plant_id: str,
    prediction_length: int,
    freq: str,
) -> str:
    key = "|".join(
        [
            str(Path(config_path)),
            str(Path(model_path)),
            plant_id,
            str(prediction_length),
            freq,
        ]
    )
    return str(uuid5(NAMESPACE_URL, key))
