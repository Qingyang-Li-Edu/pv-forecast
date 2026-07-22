"""Top-level PV forecast pipeline configuration."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from solar_power_forecast.configs.artifacts_config import ArtifactConfig
from solar_power_forecast.configs.data_source_config import DataSourceConfig
from solar_power_forecast.configs.forecast_postprocessing_config import ForecastPostprocessingConfig
from solar_power_forecast.configs.forecast_profile_config import ForecastProfileConfig
from solar_power_forecast.configs.model_spec_config import ModelSpecConfig
from solar_power_forecast.configs.pipeline_config_factory import pipeline_config_from_dict
from solar_power_forecast.configs.validation_config import ValidationConfig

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

    site_name: str = ""
    scale_name: str = "day_ahead"
    data: DataSourceConfig = field(default_factory=DataSourceConfig)
    scale: ForecastProfileConfig = field(default_factory=ForecastProfileConfig)
    model: ModelSpecConfig = field(default_factory=ModelSpecConfig)
    evaluation: ValidationConfig = field(default_factory=ValidationConfig)
    postprocess: ForecastPostprocessingConfig = field(default_factory=ForecastPostprocessingConfig)
    output: ArtifactConfig = field(default_factory=ArtifactConfig)
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "PipelineConfig":
        config_path = Path(path).resolve()
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        raw = _resolve_inherit(raw, config_path.parent)
        data_root = os.environ.get("SOLAR_DATA_ROOT", _DEFAULT_DATA_ROOT)
        raw = _substitute_data_root(raw, data_root)
        return pipeline_config_from_dict(raw)

