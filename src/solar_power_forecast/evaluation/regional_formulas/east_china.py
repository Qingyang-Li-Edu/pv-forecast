"""华东地区（上海/江苏/浙江/安徽/福建）准确率公式。

分母：额定装机容量（capacity_kw），不随天气类型变化。
公式：accuracy = (1 - RMSE / capacity_kw) × 100
"""

from __future__ import annotations

import numpy as np

from solar_power_forecast.evaluation.metrics import rmse
from solar_power_forecast.evaluation.regional_formulas.base import (
    RegionalFormula,
    register,
)


@register
class EastChinaV1(RegionalFormula):
    region = "east_china"
    version = "v1"
    display_name = "华东（上海/江苏/浙江/安徽/福建）"

    def accuracy_pct(
        self,
        actual: np.ndarray,
        predicted: np.ndarray,
        *,
        capacity_kw: float,
        weather_type: str | None = None,
        daily_operating_kw: float | None = None,
    ) -> float:
        if not len(actual) or capacity_kw <= 0:
            return float("nan")
        return float((1.0 - rmse(actual, predicted) / capacity_kw) * 100.0)

    def denominator_kw(
        self,
        capacity_kw: float,
        *,
        weather_type: str | None = None,
        daily_operating_kw: float | None = None,
    ) -> float:
        return capacity_kw
