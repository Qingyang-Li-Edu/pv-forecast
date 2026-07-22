"""Output artifact configuration."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ArtifactConfig:
    root_dir: str = "outputs"
    save_model: bool = True
    save_artifacts: bool = True
    save_metrics: bool = True
    save_plot: bool = False
    train_log_filename: str = "train.log"
    forecast_filename: str = "forecast.csv"
    forecast_parquet_filename: str = "forecast.parquet"
    metrics_filename: str = "metrics.json"
    feature_importance_filename: str = "feature_importance.csv"

