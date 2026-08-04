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
from solar_power_forecast.inference.model_package_manifest import ModelManifest, load_model_manifest
from solar_power_forecast.models.lightgbm_training import PVGroupModel, order_prediction_interval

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
    prediction_length = _positive_integer(
        values.get("prediction_length", 16),
        field_name="prediction_length",
    )
    return OnlineInferenceTask(
        task_type=str(values.get("task_type") or "pv_power_forecast"),
        forecast_type=str(values.get("forecast_type") or "point"),
        forecast_scale=str(values.get("forecast_scale") or "") or None,
        prediction_length=prediction_length,
        freq=str(values.get("freq", "15min")),
    )


def _positive_integer(value: Any, *, field_name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a positive integer")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a positive integer") from exc
    if not np.isfinite(numeric) or numeric <= 0 or numeric != np.floor(numeric):
        raise ValueError(f"{field_name} must be a positive integer")
    return int(numeric)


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
    frame = _canonicalise_model_input(pd.DataFrame(request.history_features), manifest)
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


def _canonicalise_model_input(frame: pd.DataFrame, manifest: ModelManifest) -> pd.DataFrame:
    """Match the compact numeric representation used by offline dataset loading."""
    out = frame.copy()
    for column in manifest.required_feature_columns:
        out[column] = pd.to_numeric(out[column], errors="raise").astype("float32")
    out["horizon_min"] = pd.to_numeric(out["horizon_min"], errors="raise").astype("int32")
    return out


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
    if request.plant_id != manifest.plant_id:
        errors.append(f"plant_id mismatch request={request.plant_id} manifest={manifest.plant_id}")
    requested_scale = str(request.task.forecast_scale or "").strip() or None
    if (
        requested_scale is not None
        and requested_scale != manifest.scale_name
    ):
        errors.append(
            "forecast_scale mismatch "
            f"request={requested_scale} manifest={manifest.scale_name}"
        )
    if request.task.prediction_length != manifest.prediction_length:
        errors.append(
            f"prediction_length mismatch request={request.task.prediction_length} manifest={manifest.prediction_length}"
        )
    if len(frame) != request.task.prediction_length:
        errors.append(
            "history_features row count mismatch "
            f"actual={len(frame)} prediction_length={request.task.prediction_length}"
        )
    if request.task.freq != manifest.freq:
        errors.append(f"freq mismatch request={request.task.freq} manifest={manifest.freq}")
    missing = [col for col in manifest.required_request_columns if col not in frame.columns]
    if missing:
        errors.append(f"history_features missing manifest columns={missing}")
    request_horizon_numeric = pd.to_numeric(
        frame["horizon_min"], errors="coerce"
    ).to_numpy(dtype=np.float64)
    finite_request_horizon = np.isfinite(request_horizon_numeric)
    integer_request_horizon = np.zeros(len(frame), dtype=bool)
    integer_request_horizon[finite_request_horizon] = (
        request_horizon_numeric[finite_request_horizon]
        == np.floor(request_horizon_numeric[finite_request_horizon])
    )
    invalid_request_horizon = (
        ~finite_request_horizon
        | (request_horizon_numeric <= 0)
        | ~integer_request_horizon
    )
    invalid_request_horizon_count = int(invalid_request_horizon.sum())
    request_horizon_values: np.ndarray | None = None
    if invalid_request_horizon_count:
        errors.append(
            "history_features contain invalid horizon_min values "
            f"rows={invalid_request_horizon_count}: values must be finite positive integers"
        )
    else:
        request_horizon_values = request_horizon_numeric.astype(np.int64)

    if request_horizon_values is not None:
        duplicate_request_horizon_count = int(
            pd.Series(request_horizon_values).duplicated(keep=False).sum()
        )
        if duplicate_request_horizon_count:
            errors.append(
                "request horizon_min values contain duplicates "
                f"rows={duplicate_request_horizon_count}"
            )

    manifest_horizon_numeric = pd.to_numeric(
        pd.Series(manifest.horizon_minutes), errors="coerce"
    ).to_numpy(dtype=np.float64)
    finite_manifest_horizon = np.isfinite(manifest_horizon_numeric)
    integer_manifest_horizon = np.zeros(len(manifest_horizon_numeric), dtype=bool)
    integer_manifest_horizon[finite_manifest_horizon] = (
        manifest_horizon_numeric[finite_manifest_horizon]
        == np.floor(manifest_horizon_numeric[finite_manifest_horizon])
    )
    invalid_manifest_horizon = (
        ~finite_manifest_horizon
        | (manifest_horizon_numeric <= 0)
        | ~integer_manifest_horizon
    )
    invalid_manifest_horizon_count = int(invalid_manifest_horizon.sum())
    manifest_horizon_values: np.ndarray | None = None
    if invalid_manifest_horizon_count:
        errors.append(
            "manifest contains invalid horizon_minutes values "
            f"count={invalid_manifest_horizon_count}: values must be finite positive integers"
        )
    else:
        manifest_horizon_values = manifest_horizon_numeric.astype(np.int64)

    if manifest_horizon_values is not None:
        duplicate_manifest_horizon_count = int(
            pd.Series(manifest_horizon_values).duplicated(keep=False).sum()
        )
        if duplicate_manifest_horizon_count:
            errors.append(
                "manifest horizon_minutes contain duplicates "
                f"values={duplicate_manifest_horizon_count}"
            )

    if (
        request_horizon_values is not None
        and manifest_horizon_values is not None
        and sorted(request_horizon_values.tolist())
        != sorted(manifest_horizon_values.tolist())
    ):
        errors.append(
            "horizon_minutes mismatch "
            f"request={sorted(request_horizon_values.tolist())} "
            f"manifest={sorted(manifest_horizon_values.tolist())}"
        )
    issue_time = pd.to_datetime(frame["issue_time"], errors="raise")
    target_time = pd.to_datetime(frame["target_time"], errors="raise")
    if request_horizon_values is not None:
        elapsed_seconds = (target_time - issue_time).dt.total_seconds().to_numpy(
            dtype=np.float64
        )
        expected_seconds = request_horizon_values.astype(np.float64) * 60.0
        invalid_time_count = int(
            (~np.isclose(elapsed_seconds, expected_seconds, rtol=0.0, atol=1e-6)).sum()
        )
        if invalid_time_count:
            errors.append(
                "time contract failed "
                f"rows={invalid_time_count}: target_time must equal issue_time + horizon_min"
            )
        request_keys = pd.DataFrame(
            {
                "issue_time": issue_time,
                "target_time": target_time,
                "horizon_min": request_horizon_values,
            }
        )
        duplicate_key_count = int(request_keys.duplicated(keep=False).sum())
        if duplicate_key_count:
            errors.append(
                "history_features contain duplicate issue_time, target_time, horizon_min keys "
                f"rows={duplicate_key_count}"
            )
    if errors:
        raise ValueError("Invalid online inference request: " + "; ".join(errors))


def save_online_inference_request(request: OnlineInferenceRequest, path: str | Path) -> Path:
    from dataclasses import asdict

    request_path = Path(path)
    request_path.parent.mkdir(parents=True, exist_ok=True)
    request_path.write_text(json.dumps(asdict(request), ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return request_path


def save_online_inference_response(response: OnlineInferenceResponse, path: str | Path) -> Path:
    response_path = Path(path)
    response_path.parent.mkdir(parents=True, exist_ok=True)
    response_path.write_text(json.dumps(_response_protocol_dict(response), ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return response_path


def _load_model_head(model_dir: Path, manifest: ModelManifest, key: str) -> PVGroupModel:
    relative_path = manifest.model_files.get(key)
    if not relative_path:
        raise KeyError(f"Model manifest does not define prediction head: {key}")
    model = joblib.load(model_dir / relative_path)
    if not isinstance(model, PVGroupModel):
        raise TypeError(f"Prediction head {key} has unsupported type: {type(model).__name__}")
    return model


def _load_triplet(
    model_dir: Path,
    manifest: ModelManifest,
    *,
    prefix: str = "",
) -> dict[str, PVGroupModel]:
    return {
        head: _load_model_head(model_dir, manifest, f"{prefix}.{head}" if prefix else head)
        for head in ("p10", "point", "p90")
    }


def _predict_triplet(
    frame: pd.DataFrame,
    models: dict[str, PVGroupModel],
    manifest: ModelManifest,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    kwargs = {
        "capacity_kw": manifest.capacity_kw,
        "pred_csi_clip_max": manifest.pred_csi_clip_max,
    }
    lower = models["p10"].predict_power(frame, **kwargs)
    point = models["point"].predict_power(frame, **kwargs)
    upper = models["p90"].predict_power(frame, **kwargs)
    return order_prediction_interval(lower, point, upper)


def _predict_frame(frame: pd.DataFrame, model_path: Path, manifest: ModelManifest) -> pd.DataFrame:
    model_dir = model_path if model_path.is_dir() else model_path.parent
    if manifest.architecture == "multi_horizon_unified":
        scaler_path = manifest.scaler_files.get("features")
        scaled = (
            FeatureScaler.load(model_dir / scaler_path).transform(frame)
            if scaler_path
            else frame.copy()
        )
        models = _load_triplet(model_dir, manifest)
        gate_mask = scaled["p_clear_target"].to_numpy(float) > manifest.gate_threshold_kw
        lower = np.zeros(len(scaled), dtype=np.float64)
        point = np.zeros(len(scaled), dtype=np.float64)
        upper = np.zeros(len(scaled), dtype=np.float64)
        if gate_mask.any():
            lower[gate_mask], point[gate_mask], upper[gate_mask] = _predict_triplet(
                scaled.loc[gate_mask], models, manifest
            )
        out = frame.copy().reset_index(drop=True)
        out["pred_p10"] = lower
        out["pred_power"] = point
        out["pred_p90"] = upper
        out["gate_pass"] = gate_mask
        out["model_group"] = "unified"
        return out
    if manifest.architecture == "single_model":
        out = frame.copy().reset_index(drop=True)
        out["pred_p10"], out["pred_power"], out["pred_p90"] = _predict_triplet(
            out, _load_triplet(model_dir, manifest), manifest
        )
        out["model_group"] = "single_model"
        return out
    if manifest.architecture == "per_horizon":
        return _predict_per_horizon(frame, model_dir, manifest)
    raise ValueError(f"Unsupported architecture={manifest.architecture}")


def _predict_per_horizon(frame: pd.DataFrame, model_dir: Path, manifest: ModelManifest) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for horizon in manifest.horizon_minutes:
        group = frame.loc[frame["horizon_min"].astype(int) == int(horizon)]
        if group.empty:
            continue
        part = group.copy()
        lower, point, upper = _predict_triplet(
            part,
            _load_triplet(model_dir, manifest, prefix=f"h{int(horizon)}"),
            manifest,
        )
        route = manifest.fallback_routes[str(int(horizon))]
        if route == "smart_persistence":
            point = np.clip(
                part["csi_issue"].to_numpy(float) * part["p_clear_target"].to_numpy(float),
                0.0,
                manifest.capacity_kw,
            )
            lower, point, upper = order_prediction_interval(lower, point, upper)
        part["pred_p10"] = lower
        part["pred_power"] = point
        part["pred_p90"] = upper
        part["single_point_route"] = (
            "smart_persistence_fallback" if route == "smart_persistence" else "lightgbm"
        )
        part["model_group"] = f"h{int(horizon)}"
        parts.append(part)
    if not parts:
        raise ValueError("Online request contains no horizons supported by the model manifest")
    return pd.concat(parts, ignore_index=True)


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
