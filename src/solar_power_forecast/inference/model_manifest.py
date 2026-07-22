"""Model manifest for offline/online PV forecast consistency."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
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
    scaling_columns: list[str] = field(default_factory=list)
    interval_offsets: dict[str, float] = field(default_factory=dict)
    online_request_contract: dict[str, Any] = field(default_factory=dict)
    manifest_version: int = 1


def build_model_manifest(
    config: PipelineConfig,
    *,
    required_feature_columns: list[str],
    model_files: dict[str, str],
    interval_offsets: dict[str, float] | None = None,
) -> ModelManifest:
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
        scaling_columns=list(config.model.scaling_columns),
        interval_offsets=dict(interval_offsets or {}),
        online_request_contract={
            "input_feature_boundary": "upstream",
            "description": (
                "Online requests must provide already-built PV feature rows. "
                "The service validates manifest columns and does not build missing features."
            ),
            "forbids_feature_builder_fallback": True,
        },
    )


def save_model_manifest(manifest: ModelManifest, model_dir: str | Path) -> Path:
    output = Path(model_dir) / MANIFEST_FILENAME
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(asdict(manifest), ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Saved model manifest path=%s", output)
    return output


def load_model_manifest(model_path: str | Path) -> ModelManifest:
    manifest_path = _manifest_path(model_path)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Model manifest not found: {manifest_path}")
    values = json.loads(manifest_path.read_text(encoding="utf-8"))
    values.setdefault("scaling_columns", [])
    values.setdefault("interval_offsets", {})
    values.setdefault("online_request_contract", {})
    return ModelManifest(**values)


def _manifest_path(model_path: str | Path) -> Path:
    path = Path(model_path)
    model_dir = path if path.is_dir() else path.parent
    return model_dir / MANIFEST_FILENAME

