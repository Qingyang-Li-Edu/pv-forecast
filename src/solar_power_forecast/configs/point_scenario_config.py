"""Point forecast scenario configuration."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PointScenarioConfig:
    prediction_interval_enabled: bool = True
    probabilistic_output_enabled: bool = False
