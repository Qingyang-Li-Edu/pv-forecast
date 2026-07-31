"""Tests for model registry."""

from types import SimpleNamespace

import pytest

from solar_power_forecast.models.model_registry import (
    SUPPORTED_MODELS,
    build_model,
    require_supported_model,
)
from solar_power_forecast.models.lightgbm_training import PVLightGBMForecaster


def test_supported_models_match_public_training_contract():
    assert SUPPORTED_MODELS == {"lightgbm"}


def test_require_supported_model_passes():
    for name in SUPPORTED_MODELS:
        require_supported_model(name)


def test_require_supported_model_raises():
    with pytest.raises(ValueError, match="Unsupported model"):
        require_supported_model("xgboost")


def test_build_model_unknown_raises():
    class FakeConfig:
        class model:
            name = "nonexistent"
    with pytest.raises(ValueError, match="Unknown model"):
        build_model(FakeConfig())


def test_build_model_returns_current_lightgbm_forecaster_contract():
    config = SimpleNamespace(
        model=SimpleNamespace(
            name="lightgbm",
            features=("signal",),
            architecture="single_model",
        )
    )

    model = build_model(config)

    assert isinstance(model, PVLightGBMForecaster)
    assert model.config is config
    for method_name in ("fit", "predict", "save", "required_feature_columns"):
        assert callable(getattr(model, method_name))
