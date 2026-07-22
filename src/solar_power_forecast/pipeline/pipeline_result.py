"""Pipeline run result contracts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass
class PipelineRunResult:
    site_name: str
    scale_name: str
    forecast: pd.DataFrame
    metrics: dict[str, object]
    train_data: pd.DataFrame
    test_data: pd.DataFrame
    output_dir: Path
    model_path: Path | None = None
    manifest_path: Path | None = None
    forecast_csv_path: Path | None = None
    forecast_parquet_path: Path | None = None
    metrics_path: Path | None = None
    feature_importance_path: Path | None = None

