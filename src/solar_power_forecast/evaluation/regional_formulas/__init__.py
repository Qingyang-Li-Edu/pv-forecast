"""Pluggable regional accuracy formula registry.

Usage::

    from solar_power_forecast.evaluation.regional_formulas import get_formula

    formula = get_formula("east_china")           # default v1
    acc = formula.accuracy_pct(actual, predicted, capacity_kw=110.0)

    formula = get_formula("southern_grid", "v1")
    acc = formula.accuracy_pct(
        actual, predicted,
        capacity_kw=110.0,
        weather_type="sunny",
        daily_operating_kw=95.0,
    )
"""

from solar_power_forecast.evaluation.regional_formulas.base import (
    RegionalFormula,
    get_formula,
    list_formulas,
    register,
)

import solar_power_forecast.evaluation.regional_formulas.east_china as _east_china  # noqa: F401
import solar_power_forecast.evaluation.regional_formulas.southern_grid as _southern_grid  # noqa: F401

__all__ = [
    "RegionalFormula",
    "get_formula",
    "list_formulas",
    "register",
]
