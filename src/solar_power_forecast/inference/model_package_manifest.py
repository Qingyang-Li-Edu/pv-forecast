"""Model manifest for offline/online PV forecast consistency."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any

from solar_power_forecast.configs import PipelineConfig

logger = logging.getLogger(__name__)

MANIFEST_FILENAME = "model_manifest.json"


@dataclass(frozen=True)
class ModelManifest:
    model_name: str
    model_type: str
    architecture: str
    site_name: str
    scale_name: str
    plant_id: str
    prediction_length: int
    horizon_minutes: list[int]
    freq: str
    capacity_kw: float
    csi_clip_max: float
    pred_csi_clip_max: float
    gate_threshold_kw: float
    required_feature_columns: list[str]
    required_request_columns: list[str]
    model_files: dict[str, str]
    scaler_files: dict[str, str] = field(default_factory=dict)
    fallback_routes: dict[str, str] = field(default_factory=dict)
    random_seed: int = 42
    interval_method: str = ""
    created_at_utc: str = ""
    scaling_columns: list[str] = field(default_factory=list)
    run_id: str = ""
    data_path: str = ""
    dataset_sha256: str = ""
    dataset_manifest_sha256: str = ""
    config_sha256: str = ""
    split_counts: dict[str, int] = field(default_factory=dict)
    test_target_dates: list[str] = field(default_factory=list)
    issue_hours_local: list[int] = field(default_factory=list)
    timezone: str = ""
    interval_calibration: dict[str, Any] = field(default_factory=dict)
    manifest_version: int = 3


def build_model_manifest(
    config: PipelineConfig,
    *,
    required_feature_columns: list[str],
    model_files: dict[str, str],
    scaler_files: dict[str, str] | None = None,
    fallback_routes: dict[str, str] | None = None,
    run_id: str = "",
    dataset_sha256: str = "",
    dataset_manifest_sha256: str = "",
    config_sha256: str = "",
    split_counts: dict[str, int] | None = None,
    test_target_dates: list[str] | None = None,
    interval_calibration: dict[str, Any] | None = None,
) -> ModelManifest:
    required_model_keys = (
        {
            f"h{int(horizon)}.{head}"
            for horizon in config.scale.horizon_minutes
            for head in ("p10", "point", "p90")
        }
        if config.model.architecture == "per_horizon"
        else {"p10", "point", "p90"}
    )
    missing_model_keys = sorted(required_model_keys - set(model_files))
    if missing_model_keys:
        raise ValueError(f"model_files missing prediction heads: {missing_model_keys}")

    routes = dict(fallback_routes or {})
    if config.model.architecture == "per_horizon":
        required_route_keys = {str(int(horizon)) for horizon in config.scale.horizon_minutes}
        missing_route_keys = sorted(required_route_keys - set(routes))
        if missing_route_keys:
            raise ValueError(f"fallback_routes missing horizons: {missing_route_keys}")
        invalid_routes = sorted(
            route for route in routes.values() if route not in {"lightgbm", "smart_persistence"}
        )
        if invalid_routes:
            raise ValueError(f"fallback_routes contain unsupported routes: {invalid_routes}")

    calibration = dict(interval_calibration or {})
    return ModelManifest(
        model_name=config.model.name,
        model_type=config.model.name,
        architecture=config.model.architecture,
        site_name=config.site_name,
        scale_name=config.scale.name,
        plant_id=config.data.plant_id or config.site_name,
        prediction_length=config.scale.prediction_length,
        horizon_minutes=[int(h) for h in config.scale.horizon_minutes],
        freq=config.scale.freq,
        capacity_kw=float(config.data.capacity_kw),
        csi_clip_max=float(config.data.csi_clip_max),
        pred_csi_clip_max=float(config.data.pred_csi_clip_max),
        gate_threshold_kw=float(config.data.gate_threshold_kw),
        required_feature_columns=list(required_feature_columns),
        required_request_columns=["issue_time", "target_time", "horizon_min", *required_feature_columns],
        model_files=dict(model_files),
        scaler_files=dict(scaler_files or {}),
        fallback_routes=routes,
        random_seed=int(config.model.random_state),
        interval_method=str(calibration.get("method") or ""),
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        scaling_columns=list(config.model.scaling_columns),
        run_id=run_id,
        data_path=config.data.path,
        dataset_sha256=dataset_sha256,
        dataset_manifest_sha256=dataset_manifest_sha256,
        config_sha256=config_sha256,
        split_counts=dict(split_counts or {}),
        test_target_dates=list(test_target_dates or []),
        issue_hours_local=[int(hour) for hour in config.data.issue_hours_local],
        timezone=config.data.timezone,
        interval_calibration=calibration,
    )


def save_model_manifest(manifest: ModelManifest, model_dir: str | Path) -> Path:
    output = Path(model_dir) / MANIFEST_FILENAME
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(asdict(manifest), ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Saved model manifest file=%s", output.name)
    return output


def load_model_manifest(model_path: str | Path) -> ModelManifest:
    manifest_path = _manifest_path(model_path)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Model manifest not found: {manifest_path}")
    values = json.loads(manifest_path.read_text(encoding="utf-8"))
    values.pop("interval_offsets", None)
    values.setdefault("scaler_files", {})
    values.setdefault("fallback_routes", {})
    values.setdefault("random_seed", 42)
    values.setdefault("interval_method", "")
    values.setdefault("created_at_utc", "")
    values.setdefault("scaling_columns", [])
    values.setdefault("run_id", "")
    values.setdefault("data_path", "")
    values.setdefault("dataset_sha256", "")
    values.setdefault("dataset_manifest_sha256", "")
    values.setdefault("config_sha256", "")
    values.setdefault("split_counts", {})
    values.setdefault("test_target_dates", [])
    values.setdefault("issue_hours_local", [])
    values.setdefault("timezone", "")
    values.setdefault("interval_calibration", {})
    values.setdefault("manifest_version", 1)
    return ModelManifest(**values)


def _manifest_path(model_path: str | Path) -> Path:
    path = Path(model_path)
    model_dir = path if path.is_dir() else path.parent
    return model_dir / MANIFEST_FILENAME
