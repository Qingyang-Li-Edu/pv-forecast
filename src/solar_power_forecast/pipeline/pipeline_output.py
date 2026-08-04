"""Pipeline file output helpers."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


def ordered_forecast_frame(frame: pd.DataFrame) -> pd.DataFrame:
    common_columns = [
        "plant_id",
        "issue_time",
        "target_time",
        "horizon_step",
        "horizon_min",
        "target",
        "pred_power",
        "pred_p10",
        "pred_p90",
        "baseline_smart_persistence",
        "gate_pass",
        "model_group",
        "single_point_route",
    ]
    ordered = [column for column in common_columns if column in frame.columns]
    ordered.extend(column for column in frame.columns if column not in ordered)
    return frame[ordered]


def save_forecast_csv(frame: pd.DataFrame, path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    ordered_forecast_frame(frame).to_csv(output, index=False)
    logger.info("Saved forecast CSV rows=%s path=%s", len(frame), output)


def save_forecast_parquet(frame: pd.DataFrame, path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    ordered_forecast_frame(frame).to_parquet(output, index=False)
    logger.info("Saved forecast parquet rows=%s path=%s", len(frame), output)

