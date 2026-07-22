"""Temporal dynamics (diff/slope) of sky-camera cloud image features."""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_cloud_dynamics(
    image_features: pd.DataFrame,
    *,
    base_columns: list[str],
    diff_minutes: list[int],
    slope_minutes: int,
) -> pd.DataFrame:
    out = image_features.copy().sort_values("timestamp").reset_index(drop=True)
    lookup = out.set_index("timestamp")
    for col in base_columns:
        if col not in out.columns:
            out[col] = np.nan
        for minutes in diff_minutes:
            lag_values = (out["timestamp"] - pd.Timedelta(minutes=minutes)).map(lookup[col])
            out[f"{col}_diff_{minutes}m"] = out[col] - lag_values
        lag_values = (out["timestamp"] - pd.Timedelta(minutes=slope_minutes)).map(lookup[col])
        out[f"{col}_slope_{slope_minutes}m"] = (out[col] - lag_values) / float(slope_minutes)
    return out
