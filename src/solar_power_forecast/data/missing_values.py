"""Missing value strategy registry and dataset-level missing report."""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

COLUMN_STRATEGIES: dict[str, str] = {
    # PV core columns — drop rows with missing
    "pv_power_kw": "drop",
    "csi": "drop",
    "csi_issue": "drop",
    "csi_target": "drop",
    "p_clear_target": "drop",
    "p_clear_kw": "drop",
    "target": "drop",
    "target_solar_elevation": "drop",
    # CSI lag / rolling — NaN means insufficient warmup, drop row
    "csi_lag_*": "drop",
    "csi_rollmean_*": "drop",
    "csi_rollstd_*": "drop",
    "csi_roll_std_*": "drop",
    "csi_delta_*": "drop",
    "csi_delta2_*": "drop",
    "csi_d1_rollmean_*": "drop",
    "csi_d1_rollstd_*": "drop",
    "csi_d2_rollmean_*": "drop",
    "csi_d2_rollstd_*": "drop",
    "ramp_count_*": "drop",
    # GMM soft labels — uniform distribution fallback. This precedes weather_*
    # because the generic weather pattern would otherwise match first.
    "weather_soft_*": "fill_uniform",
    "weather_prev_day_soft_*": "fill_uniform",
    # Weather variables — pass NaN to LightGBM native handler
    "weather_*": "keep_nan",
    "obs_*": "keep_nan",
    "nwp_*": "keep_nan",
    # Sky image features — missing indicator + fill 0
    "cloud_*": "fill_zero_with_indicator",
    "sun_region_*": "fill_zero_with_indicator",
}


def _resolve_strategy(col_name: str) -> str:
    """Match a column name against COLUMN_STRATEGIES, supporting '*' suffix wildcard."""
    if col_name in COLUMN_STRATEGIES:
        return COLUMN_STRATEGIES[col_name]
    for pattern, strategy in COLUMN_STRATEGIES.items():
        if pattern.endswith("*") and col_name.startswith(pattern[:-1]):
            return strategy
    return "keep_nan"


def missing_report(df: pd.DataFrame, label: str = "") -> dict[str, Any]:
    """Generate a per-column missing value report and log a summary.

    Does not modify the DataFrame — call after all other processing is done.
    """
    report: dict[str, Any] = {"label": label, "total_rows": len(df), "columns": {}}
    n_cols_with_missing = 0
    for col in df.columns:
        n_miss = int(df[col].isna().sum())
        if n_miss > 0:
            n_cols_with_missing += 1
        report["columns"][col] = {
            "n_missing": n_miss,
            "pct": round(100.0 * n_miss / max(len(df), 1), 2),
            "strategy": _resolve_strategy(col),
        }
    if n_cols_with_missing > 0:
        logger.info(
            "Missing report [%s]: %d / %d columns have NaN, total_rows=%d",
            label, n_cols_with_missing, len(df.columns), len(df),
        )
    else:
        logger.info(
            "Missing report [%s]: no missing values in %d columns",
            label, len(df.columns),
        )
    return report
