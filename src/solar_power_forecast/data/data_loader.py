"""Data loading utilities for prebuilt PV feature datasets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from solar_power_forecast.configs import DataSourceConfig


@dataclass(frozen=True)
class PVFeatureDataLoader:
    config: DataSourceConfig

    def load(self, path: str | Path | None = None) -> pd.DataFrame:
        dataset_path = Path(path or self.config.path)
        if not dataset_path.exists():
            raise FileNotFoundError(
                f"Feature dataset does not exist: {dataset_path}. "
                "Build one with `solar-forecast build-dataset` (see solar_power_forecast.data "
                "builders) or point this path at an already-built Feature Parquet."
            )
        if dataset_path.suffix == ".parquet":
            return pd.read_parquet(dataset_path)
        if dataset_path.suffix == ".csv":
            return pd.read_csv(dataset_path)
        raise ValueError(f"Unsupported feature dataset format: {dataset_path.suffix}")


CSVLoadDataLoader = PVFeatureDataLoader
