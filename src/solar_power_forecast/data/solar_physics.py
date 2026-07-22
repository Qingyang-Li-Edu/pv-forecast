"""Solar position, clear-sky irradiance, and clear-sky index (CSI)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pvlib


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
) -> pd.DataFrame:
    out = pv.copy()
    out[csi_col] = out[power_col].to_numpy(dtype=np.float64) / np.maximum(
        out[p_clear_col].to_numpy(dtype=np.float64),
        1e-3,
    )
    out[csi_col] = out[csi_col].clip(0.0, clip_max)
    return out
