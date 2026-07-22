"""Forecast postprocessing configuration."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ForecastPostprocessingConfig:
    clip_negative: bool = True
    add_prediction_interval: bool = True
    interval_quantile: float = 0.90

