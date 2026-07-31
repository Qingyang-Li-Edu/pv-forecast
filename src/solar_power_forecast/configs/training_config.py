"""Training configuration models, YAML loading, and dictionary factories."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ArtifactConfig:
    run_id: str
    root_dir: str = "outputs"
    save_model: bool = True
    save_artifacts: bool = True
    save_metrics: bool = True
    save_plot: bool = False
    train_log_filename: str = "train.log"
    forecast_filename: str = "forecast.csv"
    forecast_parquet_filename: str = "forecast.parquet"
    metrics_filename: str = "metrics.json"
    feature_importance_filename: str = "feature_importance.csv"

    def __post_init__(self) -> None:
        if not isinstance(self.run_id, str) or not self.run_id.strip():
            raise ValueError("ArtifactConfig.run_id must be non-empty")


@dataclass(frozen=True)
class DataSourceConfig:
    path: str = ""
    site: str = ""
    plant_id: str = ""
    freq: str = "15min"
    timezone: str = "Asia/Shanghai"
    capacity_kw: float = 0.0
    csi_clip_max: float = 1.25
    pred_csi_clip_max: float = 1.25
    gate_threshold_kw: float = 0.5
    issue_hours_local: tuple[int, ...] = ()


@dataclass(frozen=True)
class ForecastPostprocessingConfig:
    clip_negative: bool = True
    add_prediction_interval: bool = True
    interval_quantile: float = 0.90


@dataclass(frozen=True)
class ForecastProfileConfig:
    name: str = "day_ahead"
    freq: str = "15min"
    horizon_minutes: tuple[int, ...] = ()
    prediction_length: int = 0
    issue_frequency_minutes: int | None = None
    description: str = ""


@dataclass(frozen=True)
class ModelSpecConfig:
    name: str = "lightgbm"
    architecture: str = "single_model"
    target_type: str = "direct_csi"
    random_state: int = 42
    params: dict[str, Any] = field(default_factory=dict)
    features: tuple[str, ...] = ()
    scaling_enabled: bool = False
    scaling_columns: tuple[str, ...] = ()
    scaling_skip_patterns: tuple[str, ...] = (
        "*_missing",
        "*_valid",
        "hour_sin",
        "hour_cos",
        "month_sin",
        "month_cos",
        "weather_soft_*",
        "weather_prev_day_soft_*",
        "is_warmup_period",
        "is_generation_time",
        "horizon_min",
        "horizon_step",
    )


@dataclass(frozen=True)
class ValidationConfig:
    train_splits: tuple[str, ...] = ("train",)
    validation_splits: tuple[str, ...] = ("validation",)
    test_splits: tuple[str, ...] = ("test",)
    metrics: tuple[str, ...] = ("mae", "rmse", "mape")
    generation_only_metrics: bool = True

_DEFAULT_DATA_ROOT = str(
    Path(__file__).resolve().parents[3] / "data"
)


def _deep_merge(base: dict, override: dict) -> dict:
    merged = dict(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _resolve_inherit(raw: dict, config_dir: Path) -> dict:
    parents = raw.pop("_inherit", None)
    if not parents:
        return raw
    if isinstance(parents, str):
        parents = [parents]
    merged: dict = {}
    for parent_ref in parents:
        parent_path = (config_dir / parent_ref).resolve()
        parent_raw = yaml.safe_load(parent_path.read_text(encoding="utf-8")) or {}
        parent_raw = _resolve_inherit(parent_raw, parent_path.parent)
        merged = _deep_merge(merged, parent_raw)
    return _deep_merge(merged, raw)


def _substitute_data_root(raw: dict, data_root: str) -> dict:
    text = yaml.dump(raw, default_flow_style=False, allow_unicode=True)
    text = text.replace("${data_root}", data_root)
    return yaml.safe_load(text) or {}


@dataclass(frozen=True)
class PipelineConfig:
    """Top-level PV forecast pipeline configuration."""

    output: ArtifactConfig
    site_name: str = ""
    scale_name: str = "day_ahead"
    data: DataSourceConfig = field(default_factory=DataSourceConfig)
    scale: ForecastProfileConfig = field(default_factory=ForecastProfileConfig)
    model: ModelSpecConfig = field(default_factory=ModelSpecConfig)
    evaluation: ValidationConfig = field(default_factory=ValidationConfig)
    postprocess: ForecastPostprocessingConfig = field(default_factory=ForecastPostprocessingConfig)
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "PipelineConfig":
        config_path = Path(path).resolve()
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        raw = _resolve_inherit(raw, config_path.parent)
        data_root = os.environ.get("SOLAR_DATA_ROOT", _DEFAULT_DATA_ROOT)
        raw = _substitute_data_root(raw, data_root)
        return pipeline_config_from_dict(raw)


def _tuple(values: Any) -> tuple:
    if values is None:
        return ()
    if isinstance(values, tuple):
        return values
    if isinstance(values, list):
        return tuple(values)
    return (values,)


def _string_tuple(values: Any) -> tuple[str, ...]:
    return tuple(str(value) for value in _tuple(values))


def _int_tuple(values: Any) -> tuple[int, ...]:
    return tuple(int(value) for value in _tuple(values))


_SUPPORTED_SITES = frozenset({"hangyan", "stanford"})


def _validate_site(site: str) -> str:
    if site not in _SUPPORTED_SITES:
        raise ValueError(
            f"Unsupported site '{site}'. Must be one of: {sorted(_SUPPORTED_SITES)}"
        )
    return site


def data_config_from_dict(values: dict[str, Any]) -> DataSourceConfig:
    site = str(values.get("site") or "")
    _validate_site(site)
    return DataSourceConfig(
        path=str(values.get("path") or ""),
        site=site,
        plant_id=str(values.get("plant_id") or values.get("site") or ""),
        freq=str(values.get("freq") or "15min"),
        timezone=str(values.get("timezone") or "Asia/Shanghai"),
        capacity_kw=float(values.get("capacity_kw") or 0.0),
        csi_clip_max=float(values.get("csi_clip_max", 1.25)),
        pred_csi_clip_max=float(values.get("pred_csi_clip_max", 1.25)),
        gate_threshold_kw=float(values.get("gate_threshold_kw", 0.5)),
        issue_hours_local=_int_tuple(values.get("issue_hours_local")),
    )


def scale_config_from_dict(values: dict[str, Any], scale_name: str) -> ForecastProfileConfig:
    horizons = _int_tuple(values.get("horizon_minutes"))
    if not horizons and "horizon_range" in values:
        horizon_range = values["horizon_range"]
        horizons = tuple(
            range(
                int(horizon_range["start"]),
                int(horizon_range["stop"]) + 1,
                int(horizon_range.get("step", 15)),
            )
        )
    return ForecastProfileConfig(
        name=str(values.get("name") or scale_name),
        freq=str(values.get("freq") or "15min"),
        horizon_minutes=horizons,
        prediction_length=int(values.get("prediction_length") or len(horizons)),
        issue_frequency_minutes=(
            int(values["issue_frequency_minutes"])
            if values.get("issue_frequency_minutes") is not None
            else None
        ),
        description=str(values.get("description") or ""),
    )


def model_config_from_dict(values: dict[str, Any]) -> ModelSpecConfig:
    scaling = values.get("scaling") or {}
    return ModelSpecConfig(
        name=str(values.get("name") or "lightgbm"),
        architecture=str(values.get("architecture") or "single_model"),
        target_type=str(values.get("target_type") or "direct_csi"),
        random_state=int(values.get("random_state", 42)),
        params=dict(values.get("params") or {}),
        features=_string_tuple(values.get("features")),
        scaling_enabled=bool(scaling.get("enabled", False)),
        scaling_columns=_string_tuple(scaling.get("columns")),
    )


def validation_config_from_dict(values: dict[str, Any]) -> ValidationConfig:
    return ValidationConfig(
        train_splits=_string_tuple(values.get("train_splits") or ["train"]),
        validation_splits=_string_tuple(values.get("validation_splits") or ["validation"]),
        test_splits=_string_tuple(values.get("test_splits") or ["test"]),
        metrics=_string_tuple(values.get("metrics") or ["mae", "rmse", "mape"]),
        generation_only_metrics=bool(values.get("generation_only_metrics", True)),
    )


def postprocess_config_from_dict(values: dict[str, Any]) -> ForecastPostprocessingConfig:
    return ForecastPostprocessingConfig(
        clip_negative=bool(values.get("clip_negative", True)),
        add_prediction_interval=bool(values.get("add_prediction_interval", True)),
        interval_quantile=float(values.get("interval_quantile", 0.90)),
    )


def artifact_config_from_dict(values: dict[str, Any]) -> ArtifactConfig:
    run_id = str(values.get("run_id") or "").strip()
    if not run_id:
        raise ValueError("output.run_id must be non-empty")
    return ArtifactConfig(
        run_id=run_id,
        root_dir=str(values.get("root_dir") or "outputs"),
        save_model=bool(values.get("save_model", True)),
        save_artifacts=bool(values.get("save_artifacts", True)),
        save_metrics=bool(values.get("save_metrics", True)),
        save_plot=bool(values.get("save_plot", False)),
        train_log_filename=str(values.get("train_log_filename") or "train.log"),
        forecast_filename=str(values.get("forecast_filename") or "forecast.csv"),
        forecast_parquet_filename=str(
            values.get("forecast_parquet_filename") or "forecast.parquet"
        ),
        metrics_filename=str(values.get("metrics_filename") or "metrics.json"),
        feature_importance_filename=str(
            values.get("feature_importance_filename") or "feature_importance.csv"
        ),
    )


def pipeline_config_from_dict(raw: dict[str, Any]) -> PipelineConfig:
    scale_name = str(raw.get("scale_name") or raw.get("scale", {}).get("name") or "day_ahead")
    site_name = str(raw.get("site_name") or raw.get("data", {}).get("site") or "")
    _validate_site(site_name)
    return PipelineConfig(
        site_name=site_name,
        scale_name=scale_name,
        data=data_config_from_dict(raw.get("data") or {}),
        scale=scale_config_from_dict(raw.get("scale") or {}, scale_name),
        model=model_config_from_dict(raw.get("model") or {}),
        evaluation=validation_config_from_dict(raw.get("evaluation") or {}),
        postprocess=postprocess_config_from_dict(raw.get("postprocess") or {}),
        output=artifact_config_from_dict(raw.get("output") or {}),
        raw=dict(raw),
    )
