"""南方电网准确率公式。

分母根据天气类型切换：
  - 晴天（sunny）：当日开机容量（daily_operating_kw）
  - 非晴天：额定装机容量的 20%

公式：accuracy = (1 - RMSE / denominator) × 100
"""

from __future__ import annotations

import numpy as np

from solar_power_forecast.evaluation.metrics import rmse
from solar_power_forecast.evaluation.regional_formulas.base import (
    RegionalFormula,
    register,
)


@register
class SouthernGridV1(RegionalFormula):
    region = "southern_grid"
    version = "v1"
    display_name = "南方电网"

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
        denom = self.denominator_kw(
            capacity_kw,
            weather_type=weather_type,
            daily_operating_kw=daily_operating_kw,
        )
        if denom <= 0:
            return float("nan")
        return float((1.0 - rmse(actual, predicted) / denom) * 100.0)

    def denominator_kw(
        self,
        capacity_kw: float,
        *,
        weather_type: str | None = None,
        daily_operating_kw: float | None = None,
    ) -> float:
        if weather_type == "sunny" and daily_operating_kw is not None and daily_operating_kw > 0:
            return daily_operating_kw
        return 0.2 * capacity_kw
