"""Solar position, clear-sky irradiance, and clear-sky index (CSI)."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pvlib

logger = logging.getLogger(__name__)


def solar_position_and_clear_sky(
    timestamps: pd.Series | pd.DatetimeIndex,
    *,
    latitude: float,
    longitude: float,
    altitude_m: float,
    timezone: str,
    capacity_kw: float,
    model: str = "ineichen",
) -> pd.DataFrame:
    times = pd.DatetimeIndex(pd.to_datetime(timestamps))
    if times.tz is None:
        times_local = times.tz_localize(timezone, ambiguous=True, nonexistent="shift_forward")
    else:
        times_local = times.tz_convert(timezone)

    site = pvlib.location.Location(latitude, longitude, altitude=altitude_m, tz=timezone)
    solar_pos = site.get_solarposition(times_local)
    clear_sky = site.get_clearsky(times_local, model=model)
    out = pd.DataFrame(
        {
            "timestamp": pd.DatetimeIndex(times_local).tz_localize(None),
            "solar_zenith": solar_pos["zenith"].to_numpy(dtype=np.float64),
            "solar_azimuth": solar_pos["azimuth"].to_numpy(dtype=np.float64),
            "solar_elevation": solar_pos["elevation"].to_numpy(dtype=np.float64),
            "ghi_clear_sky": clear_sky["ghi"].to_numpy(dtype=np.float64),
        }
    )
    out["p_clear_kw"] = (capacity_kw * out["ghi_clear_sky"] / 1000.0).clip(0.0, capacity_kw)
    out.loc[out["solar_elevation"] <= 0, "p_clear_kw"] = 0.0
    return out


def add_csi(
    pv: pd.DataFrame,
    *,
    power_col: str,
    p_clear_col: str,
    csi_col: str = "csi",
    clip_max: float = 1.5,
    raw_csi_col: str | None = None,
) -> pd.DataFrame:
    """Add model CSI and, optionally, an unclipped daytime CSI for QA.

    Clear-sky power at night is zero, so a PV/clear-sky ratio has no physical
    meaning then.  The model receives a deterministic zero CSI for those rows;
    the optional raw column keeps only daytime ratios for anomaly checks.
    """
    out = pv.copy()
    power = out[power_col].to_numpy(dtype=np.float64)
    clear_power = out[p_clear_col].to_numpy(dtype=np.float64)
    is_daytime = clear_power > 0.0

    raw_csi = np.full(len(out), np.nan, dtype=np.float64)
    np.divide(power, clear_power, out=raw_csi, where=is_daytime)
    if raw_csi_col:
        out[raw_csi_col] = raw_csi

    model_csi = np.clip(raw_csi, 0.0, clip_max)
    model_csi[clear_power <= 0.0] = 0.0
    out[csi_col] = model_csi
    return out


def flag_csi_outliers(
    pv: pd.DataFrame,
    *,
    csi_col: str = "csi",
    solar_elevation_col: str = "solar_elevation",
    csi_upper: float = 1.5,
) -> pd.DataFrame:
    """Add is_csi_outlier column: daytime CSI exceeding csi_upper.

    Does not filter rows — used for QA logging only.
    """
    out = pv.copy()
    is_daytime = out[solar_elevation_col] > 0
    out["is_csi_outlier"] = is_daytime & (out[csi_col] > csi_upper)
    n_outlier = int(out["is_csi_outlier"].sum())
    n_daytime = int(is_daytime.sum())
    if n_outlier > 0:
        logger.warning(
            "CSI outliers: %d / %d daytime records (%.1f%%) exceed %.2f",
            n_outlier, n_daytime, 100.0 * n_outlier / max(n_daytime, 1), csi_upper,
        )
    return out
