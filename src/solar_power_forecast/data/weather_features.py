"""Causal (issue-time) weather lag features — Spec v1 Module C."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

CAUSAL_FAST_VARS = ["shortwave_radiation", "direct_normal_irradiance", "diffuse_radiation"]
CAUSAL_FAST_LAGS_H = [0, 1, 2, 3]

CAUSAL_MID_VARS = ["cloud_cover", "cloud_cover_low", "cloud_cover_mid", "cloud_cover_high"]
CAUSAL_MID_LAGS_H = [0, 2]

CAUSAL_SLOW_VARS = ["temperature_2m", "relative_humidity_2m"]
CAUSAL_SLOW_LAGS_H = [0]


def load_raw_weather(path: str | Path) -> pd.DataFrame:
    """Load weather CSV keeping original column names for causal lag construction."""
    weather = pd.read_csv(path)
    weather["datetime"] = pd.to_datetime(weather["datetime"])
    return weather.sort_values("datetime").reset_index(drop=True)


def attach_causal_issue_weather_lags(samples: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    """Attach Spec-v1 Module C causal weather features at issue_time lags.

    All features are strictly causal: they use weather observed at or before
    issue_time. Output columns follow the pattern ``weather_{var}_lag_{N}h``.
    """
    out = samples.copy()
    out["issue_time"] = pd.to_datetime(out["issue_time"])

    weather = weather.copy()
    weather["datetime"] = pd.to_datetime(weather["datetime"])
    weather_indexed = weather.set_index("datetime").sort_index()
    weather_indexed = weather_indexed.loc[~weather_indexed.index.duplicated(keep="first")]

    lag_specs: list[tuple[str, int]] = []
    for var in CAUSAL_FAST_VARS:
        for lag in CAUSAL_FAST_LAGS_H:
            lag_specs.append((var, lag))
    for var in CAUSAL_MID_VARS:
        for lag in CAUSAL_MID_LAGS_H:
            lag_specs.append((var, lag))
    for var in CAUSAL_SLOW_VARS:
        for lag in CAUSAL_SLOW_LAGS_H:
            lag_specs.append((var, lag))

    for var, lag_h in lag_specs:
        if var not in weather_indexed.columns:
            out[f"weather_{var}_lag_{lag_h}h"] = np.nan
            continue
        lookup_time = out["issue_time"] - pd.Timedelta(hours=lag_h)
        rounded = lookup_time.dt.round("h")
        vals = weather_indexed[var].reindex(rounded)
        out[f"weather_{var}_lag_{lag_h}h"] = vals.values

    return out


def list_causal_weather_features() -> list[str]:
    """Return the full list of causal weather feature column names."""
    cols: list[str] = []
    for var in CAUSAL_FAST_VARS:
        for lag in CAUSAL_FAST_LAGS_H:
            cols.append(f"weather_{var}_lag_{lag}h")
    for var in CAUSAL_MID_VARS:
        for lag in CAUSAL_MID_LAGS_H:
            cols.append(f"weather_{var}_lag_{lag}h")
    for var in CAUSAL_SLOW_VARS:
        for lag in CAUSAL_SLOW_LAGS_H:
            cols.append(f"weather_{var}_lag_{lag}h")
    return cols
