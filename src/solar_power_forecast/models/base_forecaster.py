"""Forecast model interfaces."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from solar_power_forecast.data.data_schema import PVForecastDataset


@dataclass
class ForecastFrame:
    frame: pd.DataFrame
    timestamp_col: str = "target_time"
    item_id_col: str = "plant_id"
    prediction_col: str = "pred_power"


class BaseForecastModel(ABC):
    @abstractmethod
    def fit(
        self,
        train: PVForecastDataset,
        val: PVForecastDataset | None = None,
    ) -> BaseForecastModel:
        ...

    @abstractmethod
    def predict(self, test: PVForecastDataset) -> ForecastFrame:
        ...

    @abstractmethod
    def required_feature_columns(self) -> list[str]:
        ...

    def save(self, path: str | Path) -> dict[str, Path]:
        output = Path(path)
        output.mkdir(parents=True, exist_ok=True)
        model_path = output / "model.joblib"
        joblib.dump(self, model_path)
        return {"model": model_path}

    def training_log(self) -> dict[str, Any]:
        return {}
