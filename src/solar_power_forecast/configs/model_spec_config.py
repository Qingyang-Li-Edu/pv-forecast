"""Forecast model specification configuration."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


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
        "is_warmup_period",
        "is_generation_time",
        "horizon_min",
        "horizon_step",
    )

