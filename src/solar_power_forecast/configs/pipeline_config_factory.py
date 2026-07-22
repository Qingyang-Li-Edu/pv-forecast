"""Factory helpers for nested pipeline configuration dictionaries."""

from __future__ import annotations

from typing import Any

from solar_power_forecast.configs.artifacts_config import ArtifactConfig
from solar_power_forecast.configs.data_source_config import DataSourceConfig
from solar_power_forecast.configs.forecast_postprocessing_config import ForecastPostprocessingConfig
from solar_power_forecast.configs.forecast_profile_config import ForecastProfileConfig
from solar_power_forecast.configs.model_spec_config import ModelSpecConfig
from solar_power_forecast.configs.validation_config import ValidationConfig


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
        hr = values["horizon_range"]
        horizons = tuple(range(int(hr["start"]), int(hr["stop"]) + 1, int(hr.get("step", 15))))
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
    return ArtifactConfig(
        root_dir=str(values.get("root_dir") or "outputs"),
        save_model=bool(values.get("save_model", True)),
        save_artifacts=bool(values.get("save_artifacts", True)),
        save_metrics=bool(values.get("save_metrics", True)),
        save_plot=bool(values.get("save_plot", False)),
        train_log_filename=str(values.get("train_log_filename") or "train.log"),
        forecast_filename=str(values.get("forecast_filename") or "forecast.csv"),
        forecast_parquet_filename=str(values.get("forecast_parquet_filename") or "forecast.parquet"),
        metrics_filename=str(values.get("metrics_filename") or "metrics.json"),
        feature_importance_filename=str(values.get("feature_importance_filename") or "feature_importance.csv"),
    )


def pipeline_config_from_dict(raw: dict[str, Any]):
    from solar_power_forecast.configs.pipeline_config import PipelineConfig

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

