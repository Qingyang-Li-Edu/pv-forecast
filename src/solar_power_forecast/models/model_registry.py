"""Model registry for dispatching by model name."""

from __future__ import annotations

from typing import TYPE_CHECKING

from solar_power_forecast.models.base_forecaster import BaseForecastModel
from solar_power_forecast.models.lightgbm_forecaster import PVLightGBMForecaster

if TYPE_CHECKING:
    from solar_power_forecast.configs import PipelineConfig

_MODEL_REGISTRY: dict[str, type[BaseForecastModel]] = {
    "lightgbm": PVLightGBMForecaster,
}

SUPPORTED_MODELS = set(_MODEL_REGISTRY)


def build_model(config: "PipelineConfig") -> BaseForecastModel:
    cls = _MODEL_REGISTRY.get(config.model.name)
    if cls is None:
        raise ValueError(
            f"Unknown model={config.model.name}. "
            f"Registered: {sorted(_MODEL_REGISTRY)}"
        )
    return cls(config)


def require_supported_model(name: str) -> None:
    if name not in _MODEL_REGISTRY:
        raise ValueError(
            f"Unsupported model={name}. "
            f"Supported models: {sorted(_MODEL_REGISTRY)}"
        )
