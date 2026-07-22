"""Online inference helpers for saved PV forecasting models."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from time import perf_counter
from typing import Any
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd

from solar_power_forecast.features import FeatureScaler
from solar_power_forecast.inference.model_manifest import ModelManifest, load_model_manifest
from solar_power_forecast.models.lightgbm_forecaster import PVGroupModel

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class OnlineInferenceTask:
    task_type: str = "pv_power_forecast"
    forecast_type: str = "point"
    forecast_scale: str | None = None
    prediction_length: int = 16
    freq: str = "15min"


@dataclass(frozen=True)
class OnlineInferenceRequest:
    request_id: str | None = None
    request_time: str | None = None
    plant_id: str = ""
    task: OnlineInferenceTask = field(default_factory=OnlineInferenceTask)
    history_features: list[dict[str, Any]] = field(default_factory=list)
    forecast_options: dict[str, Any] = field(default_factory=dict)
    trace: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class OnlineInferenceResponse:
    forecast: list[dict[str, Any]]
    prediction_length: int
    freq: str
    model_type: str
    plant_id: str | None = None
    request_id: str | None = None
    response_id: str | None = None
    model_version: str | None = None
    model_name: str | None = None
    scale_name: str | None = None
    response_time: str | None = None
    task_status: str = "COMPLETED"
    task_type: str = "pv_power_forecast"
    forecast_type: str = "point"
    forecast_scale: str | None = None
    model_inference_time_ms: float | None = None
    warnings: list[str] = field(default_factory=list)


def load_online_inference_request(path: str | Path) -> OnlineInferenceRequest:
    values = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(values, dict):
        raise ValueError("Online inference request JSON must be an object")
    return online_inference_request_from_dict(values)


def online_inference_request_from_dict(values: dict[str, Any]) -> OnlineInferenceRequest:
    plant_id = str(values.get("plant_id") or "").strip()
    if not plant_id:
        raise ValueError("plant_id is required")
    task_values = values.get("task") or {}
    history_features = values.get("history_features") or []
    forecast_options = values.get("forecast_options") or {}
    trace = values.get("trace") or {}
    if not isinstance(history_features, list):
        raise ValueError("history_features must be an array")
    if not isinstance(forecast_options, dict):
        raise ValueError("forecast_options must be an object")
    if not isinstance(trace, dict):
        raise ValueError("trace must be an object")
    return OnlineInferenceRequest(
        request_id=str(values.get("request_id") or "") or None,
        request_time=str(values.get("request_time") or "") or None,
        plant_id=plant_id,
        task=_task_from_dict(task_values),
        history_features=history_features,
        forecast_options=forecast_options,
        trace=trace,
    )


def _task_from_dict(values: dict[str, Any]) -> OnlineInferenceTask:
    return OnlineInferenceTask(
        task_type=str(values.get("task_type") or "pv_power_forecast"),
        forecast_type=str(values.get("forecast_type") or "point"),
        forecast_scale=str(values.get("forecast_scale") or "") or None,
        prediction_length=int(values.get("prediction_length", 16)),
        freq=str(values.get("freq", "15min")),
    )


def run_online_inference_from_json(
    path: str | Path,
    model_path: str | Path,
    output_path: str | Path | None = None,
) -> OnlineInferenceResponse:
    response = run_online_inference(load_online_inference_request(path), model_path=model_path)
    if output_path is not None:
        save_online_inference_response(response, output_path)
    return response


def run_online_inference(request: OnlineInferenceRequest, model_path: str | Path) -> OnlineInferenceResponse:
    manifest = load_model_manifest(model_path)
    validate_request_schema(request)
    validate_model_compatibility(request, manifest)
    frame = pd.DataFrame(request.history_features).copy()
    inference_started = perf_counter()
    forecast = _predict_frame(frame, Path(model_path), manifest)
    model_inference_time_ms = (perf_counter() - inference_started) * 1000.0
    response = OnlineInferenceResponse(
        forecast=_forecast_records(forecast),
        prediction_length=request.task.prediction_length,
        freq=request.task.freq,
        model_type=manifest.model_type,
        plant_id=request.plant_id,
        request_id=request.request_id,
        response_id=request.request_id or str(uuid4()),
        model_version=str(manifest.manifest_version),
        model_name=manifest.model_name,
        scale_name=manifest.scale_name,
        response_time=datetime.now(timezone.utc).isoformat(),
        task_type=request.task.task_type,
        forecast_type=request.task.forecast_type,
        forecast_scale=request.task.forecast_scale or manifest.scale_name,
        model_inference_time_ms=model_inference_time_ms,
    )
    logger.info("online_inference_complete rows=%s model=%s scale=%s", len(response.forecast), manifest.model_name, manifest.scale_name)
    return response


def validate_request_schema(request: OnlineInferenceRequest) -> None:
    if not request.plant_id:
        raise ValueError("plant_id is required")
    if not request.history_features:
        raise ValueError("Online inference request requires non-empty history_features records")
    frame = pd.DataFrame(request.history_features)
    _require_columns(frame, ["issue_time", "target_time", "horizon_min"], "history_features")


def validate_model_compatibility(request: OnlineInferenceRequest, manifest: ModelManifest) -> None:
    frame = pd.DataFrame(request.history_features)
    errors: list[str] = []
    if request.task.prediction_length != manifest.prediction_length:
        errors.append(
            f"prediction_length mismatch request={request.task.prediction_length} manifest={manifest.prediction_length}"
        )
    if request.task.freq != manifest.freq:
        errors.append(f"freq mismatch request={request.task.freq} manifest={manifest.freq}")
    missing = [col for col in manifest.required_request_columns if col not in frame.columns]
    if missing:
        errors.append(f"history_features missing manifest columns={missing}")
    if set(frame["horizon_min"].astype(int)) - set(manifest.horizon_minutes):
        errors.append("request horizons are outside manifest horizon_minutes")
    if errors:
        raise ValueError("Invalid online inference request: " + "; ".join(errors))


def save_online_inference_response(response: OnlineInferenceResponse, path: str | Path) -> Path:
    response_path = Path(path)
    response_path.parent.mkdir(parents=True, exist_ok=True)
    response_path.write_text(json.dumps(_response_protocol_dict(response), ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return response_path


def _resolve_model_file(model_dir: Path, model_files: dict[str, str]) -> Path:
    """Resolve the primary model file from the manifest's model_files dict.

    Accepts either the canonical key ``"model"`` or the legacy ``"group_a_model"``
    key written by earlier pipeline versions.
    """
    if "model" in model_files:
        return model_dir / model_files["model"]
    # Legacy fallback: first key that is not "scalers"
    for key, filename in model_files.items():
        if key != "scalers":
            return model_dir / filename
    raise KeyError(f"Cannot find model file in manifest model_files: {list(model_files.keys())}")


def _predict_frame(frame: pd.DataFrame, model_path: Path, manifest: ModelManifest) -> pd.DataFrame:
    model_dir = model_path if model_path.is_dir() else model_path.parent
    if manifest.architecture == "multi_horizon_unified":
        scaler = FeatureScaler.load(model_dir / manifest.model_files["scalers"])
        model: PVGroupModel = joblib.load(_resolve_model_file(model_dir, manifest.model_files))
        scaled = scaler.transform(frame)
        gate_mask = scaled["p_clear_target"].to_numpy(float) > manifest.gate_threshold_kw
        pred = np.zeros(len(scaled), dtype=np.float64)
        if gate_mask.any():
            pred[gate_mask] = model.predict_power(
                scaled.loc[gate_mask],
                capacity_kw=manifest.capacity_kw,
                pred_csi_clip_max=manifest.pred_csi_clip_max,
            )
        out = frame.copy()
        out["pred_power"] = pred
        out["gate_pass"] = gate_mask
        out["model_group"] = "unified"
        _add_width_intervals(out, manifest)
        return out
    if manifest.architecture == "single_model":
        model: PVGroupModel = joblib.load(_resolve_model_file(model_dir, manifest.model_files))
        out = frame.copy()
        out["pred_power"] = model.predict_power(
            out,
            capacity_kw=manifest.capacity_kw,
            pred_csi_clip_max=manifest.pred_csi_clip_max,
        )
        _add_width_intervals(out, manifest)
        out["model_group"] = "single_model"
        return out
    if manifest.architecture == "per_horizon":
        return _predict_per_horizon(frame, model_dir, manifest)
    raise ValueError(f"Unsupported architecture={manifest.architecture}")


def _predict_per_horizon(frame: pd.DataFrame, model_dir: Path, manifest: ModelManifest) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for horizon, group in frame.groupby(frame["horizon_min"].astype(int)):
        artifact = joblib.load(model_dir / manifest.model_files[f"h{int(horizon)}_model"])
        model = artifact["model"]
        features = artifact["features"]
        part = group.copy()
        residual = model.predict(part[features])
        pred_csi = np.clip(part["csi_issue"].to_numpy(float) + residual, 0.0, manifest.csi_clip_max)
        part["pred_power"] = np.clip(pred_csi * part["p_clear_target"].to_numpy(float), 0.0, manifest.capacity_kw)
        part["single_point_route"] = "lightgbm"
        part["model_group"] = f"h{int(horizon)}"
        parts.append(part)
    out = pd.concat(parts, ignore_index=True)
    _add_width_intervals(out, manifest)
    return out



def _add_width_intervals(out: pd.DataFrame, manifest: ModelManifest) -> None:
    width = out["horizon_min"].astype(int).astype(str).map(manifest.interval_offsets).fillna(0.0).to_numpy(float)
    out["pred_p10"] = np.maximum(0.0, out["pred_power"].to_numpy(float) - width)
    out["pred_p90"] = out["pred_power"].to_numpy(float) + width


def _forecast_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    columns = [
        "target_time",
        "issue_time",
        "horizon_min",
        "pred_power",
        "pred_p10",
        "pred_p90",
        "model_group",
        "single_point_route",
    ]
    present = [col for col in columns if col in frame.columns]
    return frame[present].to_dict(orient="records")


def _response_protocol_dict(response: OnlineInferenceResponse) -> dict[str, Any]:
    return {
        "code": 0,
        "message": "success",
        "request_id": response.request_id,
        "response_id": response.response_id,
        "task_status": response.task_status,
        "plant_id": response.plant_id,
        "model": {
            "model_type": response.model_type,
            "model_name": response.model_name,
            "model_version": response.model_version,
            "scale_name": response.scale_name,
        },
        "task": {
            "task_type": response.task_type,
            "forecast_type": response.forecast_type,
            "forecast_scale": response.forecast_scale,
            "prediction_length": response.prediction_length,
            "freq": response.freq,
        },
        "summary": {
            "response_time": response.response_time,
            "model_inference_time_ms": float(response.model_inference_time_ms or 0.0),
            "n_results": len(response.forecast),
        },
        "results": response.forecast,
        "warnings": list(response.warnings),
    }


def _require_columns(frame: pd.DataFrame, columns: list[str], frame_name: str) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{frame_name} missing required columns={missing}")
