"""Feature namespace.

The release pipeline consumes prebuilt feature parquet files. It intentionally
does not call feature builders when a configured dataset is missing.
"""
from solar_power_forecast.features.feature_builder import FeatureBuilder
from solar_power_forecast.features.feature_registry import (
    FEATURE_REGISTRY,
    FeatureSpec,
    resolve_external_feature_columns,
)
from solar_power_forecast.features.feature_scaler import FeatureScaler

__all__ = [
    "FEATURE_REGISTRY",
    "FeatureBuilder",
    "FeatureScaler",
    "FeatureSpec",
    "resolve_external_feature_columns",
]
