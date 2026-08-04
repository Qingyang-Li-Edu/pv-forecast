from __future__ import annotations

import numpy as np
import pytest

from solar_power_forecast.evaluation.regional_formulas import (
    RegionalFormula,
    get_formula,
    list_formulas,
)


def test_registry_lists_both_formulas():
    formulas = list_formulas()
    names = {f["region"] for f in formulas}
    assert names == {"east_china", "southern_grid"}


def test_get_east_china_returns_formula():
    formula = get_formula("east_china")
    assert isinstance(formula, RegionalFormula)
    assert formula.region == "east_china"
    assert formula.version == "v1"


def test_get_southern_grid_returns_formula():
    formula = get_formula("southern_grid")
    assert isinstance(formula, RegionalFormula)
    assert formula.region == "southern_grid"


def test_unknown_region_raises():
    with pytest.raises(ValueError, match="Unknown regional formula"):
        get_formula("northwest")


def test_east_china_accuracy():
    actual = np.array([100.0, 80.0, 60.0])
    predicted = np.array([95.0, 85.0, 55.0])
    formula = get_formula("east_china")
    acc = formula.accuracy_pct(actual, predicted, capacity_kw=110.0)
    assert 90.0 < acc < 100.0


def test_east_china_denominator_is_capacity():
    formula = get_formula("east_china")
    assert formula.denominator_kw(110.0) == 110.0
    assert formula.denominator_kw(110.0, weather_type="sunny") == 110.0


def test_southern_grid_sunny_uses_operating_capacity():
    formula = get_formula("southern_grid")
    assert formula.denominator_kw(110.0, weather_type="sunny", daily_operating_kw=95.0) == 95.0


def test_southern_grid_cloudy_uses_20pct_capacity():
    formula = get_formula("southern_grid")
    assert formula.denominator_kw(110.0, weather_type="cloudy") == pytest.approx(22.0)
    assert formula.denominator_kw(110.0) == pytest.approx(22.0)


def test_southern_grid_accuracy_differs_by_weather():
    actual = np.array([20.0, 15.0, 10.0])
    predicted = np.array([18.0, 14.0, 8.0])
    formula = get_formula("southern_grid")
    acc_sunny = formula.accuracy_pct(
        actual, predicted, capacity_kw=110.0,
        weather_type="sunny", daily_operating_kw=95.0,
    )
    acc_cloudy = formula.accuracy_pct(
        actual, predicted, capacity_kw=110.0,
        weather_type="cloudy",
    )
    assert acc_sunny > acc_cloudy
