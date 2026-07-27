"""Tests for model registry."""

import pytest

from solar_power_forecast.models.model_registry import (
    _MODEL_REGISTRY,
    build_model,
    require_supported_model,
)
from solar_power_forecast.models.base_forecaster import BaseForecastModel
from solar_power_forecast.models.lightgbm_forecaster import PVLightGBMForecaster


def test_lightgbm_registered():
    assert "lightgbm" in _MODEL_REGISTRY
    assert _MODEL_REGISTRY["lightgbm"] is PVLightGBMForecaster


def test_require_supported_model_passes():
    require_supported_model("lightgbm")


def test_require_supported_model_raises():
    with pytest.raises(ValueError, match="Unsupported model"):
        require_supported_model("xgboost")


def test_build_model_unknown_raises():
    class FakeConfig:
        class model:
            name = "nonexistent"
    with pytest.raises(ValueError, match="Unknown model"):
        build_model(FakeConfig())


def test_all_registered_models_are_subclasses():
    for name, cls in _MODEL_REGISTRY.items():
        assert issubclass(cls, BaseForecastModel), f"{name} -> {cls} is not a BaseForecastModel"
