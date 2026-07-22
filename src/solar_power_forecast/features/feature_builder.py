"""PV feature selector.

The release pipeline consumes already-built feature parquet files. This builder
only validates and selects existing columns; it never creates missing features.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from solar_power_forecast.configs.feature_engineering_config import FeatureEngineeringConfig


@dataclass
class FeatureBuilder:
    config: FeatureEngineeringConfig = field(default_factory=FeatureEngineeringConfig)
    selected_columns_: list[str] = field(default_factory=list)

    def fit_transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        self.selected_columns_ = self._resolve_columns(frame)
        return frame.loc[:, self.selected_columns_].copy()

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        if not self.selected_columns_:
            self.selected_columns_ = self._resolve_columns(frame)
        missing = [column for column in self.selected_columns_ if column not in frame.columns]
        if missing:
            raise KeyError(f"Missing prebuilt feature columns: {missing}")
        return frame.loc[:, self.selected_columns_].copy()

    def _resolve_columns(self, frame: pd.DataFrame) -> list[str]:
        requested = list(self.config.feature_columns or self.config.required_columns)
        if not requested:
            return list(frame.columns)
        missing = [column for column in requested if column not in frame.columns]
        if missing and not self.config.allow_missing:
            raise KeyError(f"Missing prebuilt feature columns: {missing}")
        return [column for column in requested if column in frame.columns]
