"""Causal (issue-time) weather lag features — Spec v1 Module C."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

CAUSAL_FAST_VARS = ["shortwave_radiation", "direct_normal_irradiance", "diffuse_radiation"]
CAUSAL_FAST_LAGS_H = [0, 1, 2, 3]

CAUSAL_MID_VARS = ["cloud_cover", "cloud_cover_low", "cloud_cover_mid", "cloud_cover_high"]
CAUSAL_MID_LAGS_H = [0, 2]

CAUSAL_SLOW_VARS = ["temperature_2m", "relative_humidity_2m"]
CAUSAL_SLOW_LAGS_H = [0]


def resample_weather_preserving_source_nans(
    weather: pd.DataFrame,
    *,
    interpolate_freq: str | None = "15min",
) -> pd.DataFrame:
    """Resample target-time weather while preserving source-timestamp NaNs.

    This helper is for target-time forecast-weather features. Its interpolation
    may use source values on both sides of an inserted timestamp, so it must
    not be used for observed weather at a forecast issue time. Use
    :func:`load_raw_weather` with :func:`attach_causal_issue_weather_lags` for
    that causal path.

    A NaN delivered by the source remains a NaN at its original timestamp.
    """
    out = weather.copy()
    out["datetime"] = pd.to_datetime(out["datetime"])
    duplicate_times = out.loc[out["datetime"].duplicated(keep=False), "datetime"].drop_duplicates()
    if not duplicate_times.empty:
        formatted_times = ", ".join(str(timestamp) for timestamp in duplicate_times.sort_values())
        raise ValueError(f"Duplicate weather datetime values: {formatted_times}")
    out = out.sort_values("datetime").reset_index(drop=True)
    if not interpolate_freq:
        return out

    source = out.set_index("datetime")
    grid_index = source.resample(interpolate_freq).asfreq().index
    timeline = source.reindex(grid_index.union(source.index).sort_values())
    interpolated = timeline.interpolate(method="time")
    interpolated.loc[source.index, source.columns] = source
    return interpolated.reset_index()


def load_raw_weather(path: str | Path) -> pd.DataFrame:
    """Load unmodified source weather rows for causal issue-time features.

    No temporal interpolation or rounding is performed. For every feature
    lookup, the builder can therefore select only a source record whose
    ``datetime`` is less than or equal to the feature lookup time.
    """
    weather = pd.read_csv(path)
    weather["datetime"] = pd.to_datetime(weather["datetime"])
    duplicate_times = weather.loc[weather["datetime"].duplicated(keep=False), "datetime"].drop_duplicates()
    if not duplicate_times.empty:
        formatted_times = ", ".join(str(timestamp) for timestamp in duplicate_times.sort_values())
        raise ValueError(f"Duplicate weather datetime values: {formatted_times}")
    return weather.sort_values("datetime").reset_index(drop=True)


def attach_causal_issue_weather_lags(samples: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    """Attach causal observed-weather features at issue-time lags.

    For ``weather_{var}_lag_{N}h``, ``lookup_time`` is ``issue_time - N hours``.
    A backward as-of join selects the most recent source weather record with
    ``source.datetime <= lookup_time``. This deliberately avoids rounding,
    nearest-neighbour matching, and interpolation with a later source value.
    A source NaN remains NaN for every lookup that resolves to that record.

    ``weather`` must contain unmodified source rows, normally returned by
    :func:`load_raw_weather`. Output columns follow the pattern
    ``weather_{var}_lag_{N}h``.
    """
    out = samples.copy()
    out["issue_time"] = pd.to_datetime(out["issue_time"])

    weather = weather.copy()
    weather["datetime"] = pd.to_datetime(weather["datetime"])
    duplicate_times = weather.loc[weather["datetime"].duplicated(keep=False), "datetime"].drop_duplicates()
    if not duplicate_times.empty:
        formatted_times = ", ".join(str(timestamp) for timestamp in duplicate_times.sort_values())
        raise ValueError(f"Duplicate weather datetime values: {formatted_times}")
    weather = weather.sort_values("datetime").reset_index(drop=True)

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

    lag_to_vars: dict[int, list[str]] = {}
    for var, lag_h in lag_specs:
        lag_to_vars.setdefault(lag_h, []).append(var)

    weather_cols: list[str] = []
    for lag_h, variables in lag_to_vars.items():
        feature_columns = {var: f"weather_{var}_lag_{lag_h}h" for var in variables}
        weather_cols.extend(feature_columns.values())
        available_vars = [var for var in variables if var in weather.columns]
        if not available_vars:
            for feature_column in feature_columns.values():
                out[feature_column] = np.nan
            continue

        lookups = pd.DataFrame(
            {
                "_sample_row": np.arange(len(out), dtype=np.int64),
                "_lookup_time": out["issue_time"] - pd.Timedelta(hours=lag_h),
            }
        ).sort_values("_lookup_time")
        matched = pd.merge_asof(
            lookups,
            weather.loc[:, ["datetime", *available_vars]],
            left_on="_lookup_time",
            right_on="datetime",
            direction="backward",
            allow_exact_matches=True,
        ).sort_values("_sample_row")

        for var, feature_column in feature_columns.items():
            if var in available_vars:
                out[feature_column] = matched[var].to_numpy()
            else:
                out[feature_column] = np.nan

    n_total = len(out)
    n_any_nan = int(out[weather_cols].isna().any(axis=1).sum())
    if n_any_nan > 0:
        logger.warning(
            "Weather feature NaN: %d / %d samples (%.1f%%)",
            n_any_nan, n_total, 100.0 * n_any_nan / max(n_total, 1),
        )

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
