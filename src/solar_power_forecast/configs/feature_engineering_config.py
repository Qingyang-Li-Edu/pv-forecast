"""Feature engineering configuration for prebuilt PV feature datasets."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FeatureEngineeringConfig:
    feature_columns: tuple[str, ...] = ()
    required_columns: tuple[str, ...] = ()
    allow_missing: bool = False
    boundary: str = "prebuilt_features_only"
