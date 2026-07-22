"""Dataset split helpers."""

from __future__ import annotations

import pandas as pd

from solar_power_forecast.configs import PipelineConfig
from solar_power_forecast.data.data_schema import PVForecastDataset


def split_feature_dataset(
    dataset: PVForecastDataset,
    config: PipelineConfig,
) -> tuple[PVForecastDataset, PVForecastDataset, PVForecastDataset]:
    return dataset.split_by_column(
        train_vals=config.evaluation.train_splits,
        val_vals=config.evaluation.validation_splits,
        test_vals=config.evaluation.test_splits,
    )
