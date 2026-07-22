"""Open-Meteo historical weather archive fetching."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import requests

OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

DEFAULT_HOURLY_VARS = [
    "shortwave_radiation",
    "direct_radiation",
    "diffuse_radiation",
    "direct_normal_irradiance",
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "wind_direction_10m",
    "cloud_cover",
    "cloud_cover_low",
    "cloud_cover_mid",
    "cloud_cover_high",
    "precipitation",
]


def fetch_open_meteo_archive(
    *,
    latitude: float,
    longitude: float,
    start_date: str,
    end_date: str,
    output_path: str | Path,
    timezone: str = "UTC",
    hourly_vars: list[str] | None = None,
    timeout_s: int = 120,
) -> dict[str, object]:
    """Fetch hourly historical weather from Open-Meteo and write it to CSV.

    Returns a small summary dict (row count, date range, per-column null counts).
    """
    hourly_vars = hourly_vars or DEFAULT_HOURLY_VARS
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ",".join(hourly_vars),
        "timezone": timezone,
    }
    response = requests.get(OPEN_METEO_ARCHIVE_URL, params=params, timeout=timeout_s)
    response.raise_for_status()
    payload = response.json()
    hourly = payload.get("hourly")
    if not hourly or "time" not in hourly:
        raise RuntimeError(f"Open-Meteo response missing hourly data: {payload}")

    weather = pd.DataFrame({"datetime": pd.to_datetime(hourly["time"])})
    for col in hourly_vars:
        if col not in hourly:
            raise KeyError(f"Open-Meteo response missing hourly variable: {col}")
        weather[col] = hourly[col]

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    weather.to_csv(output_path, index=False)

    return {
        "weather_path": str(output_path),
        "rows": int(len(weather)),
        "start": str(weather["datetime"].min()),
        "end": str(weather["datetime"].max()),
        "missing": {col: int(weather[col].isna().sum()) for col in hourly_vars},
    }
