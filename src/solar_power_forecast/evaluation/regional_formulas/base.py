"""Base class and registry for regional accuracy formulas."""

from __future__ import annotations

from typing import Any

import numpy as np

from solar_power_forecast.evaluation.metrics import rmse


class RegionalFormula:
    """Base class for regional accuracy calculation rules.

    Subclasses define how forecast accuracy is scored under a specific grid
    authority's rules.  The primary extension point is ``accuracy_pct``, which
    computes the percentage accuracy from actual and predicted arrays.
    """

    region: str = ""
    version: str = "v1"
    display_name: str = ""

    def accuracy_pct(
        self,
        actual: np.ndarray,
        predicted: np.ndarray,
        *,
        capacity_kw: float,
        weather_type: str | None = None,
        daily_operating_kw: float | None = None,
    ) -> float:
        raise NotImplementedError

    def denominator_kw(
        self,
        capacity_kw: float,
        *,
        weather_type: str | None = None,
        daily_operating_kw: float | None = None,
    ) -> float:
        return capacity_kw

    def describe(self) -> dict[str, Any]:
        return {
            "region": self.region,
            "version": self.version,
            "display_name": self.display_name,
        }


_REGISTRY: dict[tuple[str, str], type[RegionalFormula]] = {}


def register(cls: type[RegionalFormula]) -> type[RegionalFormula]:
    _REGISTRY[(cls.region, cls.version)] = cls
    return cls


def get_formula(region: str, version: str = "v1") -> RegionalFormula:
    key = (region, version)
    if key not in _REGISTRY:
        available = sorted(f"{r}/{v}" for r, v in _REGISTRY)
        raise ValueError(
            f"Unknown regional formula: {region}/{version}. "
            f"Available: {', '.join(available)}"
        )
    return _REGISTRY[key]()


def list_formulas() -> list[dict[str, Any]]:
    return [_REGISTRY[key]().describe() for key in sorted(_REGISTRY)]
