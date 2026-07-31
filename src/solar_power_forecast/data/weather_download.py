"""Open-Meteo historical weather archive fetching."""

from __future__ import annotations

import json
import logging
import math
import time
from datetime import datetime, timezone as dt_timezone
from pathlib import Path

import pandas as pd
import requests

logger = logging.getLogger(__name__)

OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_FORECAST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"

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

_GRID_STEP = 0.25  # Open-Meteo ERA5 grid resolution in degrees


def _compute_grid_points(lat: float, lon: float, grid_step: float = _GRID_STEP) -> list[tuple[float, float]]:
    """Return the four ERA5 grid corners surrounding (lat, lon)."""
    lat_lo = math.floor(lat / grid_step) * grid_step
    lat_hi = lat_lo + grid_step
    lon_lo = math.floor(lon / grid_step) * grid_step
    lon_hi = lon_lo + grid_step
    return [(lat_lo, lon_lo), (lat_lo, lon_hi), (lat_hi, lon_lo), (lat_hi, lon_hi)]


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometres between two lat/lon points."""
    r = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def _select_fetch_strategy(lat: float, lon: float, grid_step: float = _GRID_STEP) -> dict:
    """Decide whether to use quad-average or nearest single point.

    Rule: if the centre of the four surrounding grid points is closer to the
    site than the nearest individual grid point, use quad-average; otherwise
    use the nearest single point.
    """
    corners = _compute_grid_points(lat, lon, grid_step)
    center_lat = sum(c[0] for c in corners) / 4
    center_lon = sum(c[1] for c in corners) / 4
    center_dist = _haversine_km(lat, lon, center_lat, center_lon)

    dists = [(_haversine_km(lat, lon, c[0], c[1]), c) for c in corners]
    nearest_dist, nearest_point = min(dists, key=lambda x: x[0])

    if center_dist >= nearest_dist:
        logger.info(
            "Weather spatial mode=single, nearest_dist=%.1fkm <= center_dist=%.1fkm, site=(%.4f, %.4f)",
            nearest_dist, center_dist, lat, lon,
        )
        return {"mode": "single", "points": [nearest_point]}
    logger.info(
        "Weather spatial mode=quad, center_dist=%.1fkm < nearest_dist=%.1fkm, site=(%.4f, %.4f)",
        center_dist, nearest_dist, lat, lon,
    )
    return {"mode": "quad", "points": corners}


def _fetch_with_retry(url: str, params: dict, timeout_s: int, max_retries: int = 5) -> requests.Response:
    """GET request with exponential backoff on 429 / 5xx errors."""
    delay = 5.0
    for attempt in range(max_retries):
        response = requests.get(url, params=params, timeout=timeout_s)
        if response.status_code == 429 or response.status_code >= 500:
            if attempt == max_retries - 1:
                response.raise_for_status()
            logger.warning(
                "HTTP %d from Open-Meteo (attempt %d/%d), retrying in %.0fs…",
                response.status_code, attempt + 1, max_retries, delay,
            )
            time.sleep(delay)
            delay = min(delay * 2, 60.0)
            continue
        response.raise_for_status()
        return response
    response.raise_for_status()
    return response  # unreachable


def _fetch_and_average(
    url: str,
    *,
    points: list[tuple[float, float]],
    start_date: str,
    end_date: str,
    hourly_vars: list[str],
    timezone: str,
    extra_params: dict | None = None,
    timeout_s: int = 120,
) -> pd.DataFrame:
    """Fetch weather for one or more lat/lon points and return averaged DataFrame."""
    frames: list[pd.DataFrame] = []
    for lat, lon in points:
        params: dict = {
            "latitude": lat,
            "longitude": lon,
            "start_date": start_date,
            "end_date": end_date,
            "hourly": ",".join(hourly_vars),
            "timezone": timezone,
        }
        if extra_params:
            params.update(extra_params)
        response = _fetch_with_retry(url, params, timeout_s)
        payload = response.json()
        hourly = payload.get("hourly")
        if not hourly or "time" not in hourly:
            raise RuntimeError(f"Open-Meteo response missing hourly data: {payload}")
        df = pd.DataFrame({"datetime": pd.to_datetime(hourly["time"])})
        for col in hourly_vars:
            if col not in hourly:
                raise KeyError(f"Open-Meteo response missing variable: {col}")
            df[col] = hourly[col]
        frames.append(df)

    if len(frames) == 1:
        return frames[0]

    # Average numeric columns across the four grid points
    base = frames[0][["datetime"]].copy()
    for col in hourly_vars:
        stacked = pd.concat([f[col] for f in frames], axis=1)
        base[col] = stacked.mean(axis=1)
    return base


def _write_weather_metadata(
    output_path: Path,
    *,
    api_url: str,
    source: str,
    latitude: float,
    longitude: float,
    start_date: str,
    end_date: str,
    timezone: str,
    hourly_vars: list[str],
    spatial_mode: str,
    points: list[tuple[float, float]],
    rows: int,
    missing: dict[str, int],
    model: str | None = None,
    temporal_availability: dict[str, object] | None = None,
) -> Path:
    """Persist the API provenance required to reuse a weather CSV."""
    metadata_path = output_path.with_suffix(".meta.json")
    metadata = {
        "source": source,
        "api_url": api_url,
        "model": model,
        "requested_at_utc": datetime.now(dt_timezone.utc).isoformat(),
        "site": {"latitude": latitude, "longitude": longitude},
        "start_date": start_date,
        "end_date": end_date,
        "timezone": timezone,
        "hourly_variables": hourly_vars,
        "spatial_mode": spatial_mode,
        "grid_points": [{"latitude": lat, "longitude": lon} for lat, lon in points],
        "rows": rows,
        "missing": missing,
    }
    if temporal_availability is not None:
        metadata["temporal_availability"] = temporal_availability
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return metadata_path


def fetch_open_meteo_archive(
    *,
    latitude: float,
    longitude: float,
    start_date: str,
    end_date: str,
    output_path: str | Path,
    timezone: str = "UTC",
    hourly_vars: list[str] | None = None,
    spatial_mode: str = "auto",
    timeout_s: int = 120,
) -> dict[str, object]:
    """Fetch hourly historical weather from Open-Meteo and write it to CSV.

    Parameters
    ----------
    spatial_mode : {"auto", "single", "quad"}
        "auto"   — choose single vs quad based on distance heuristic (default).
        "single" — always use the nearest single grid point.
        "quad"   — always average the four surrounding grid points.

    Returns a small summary dict (row count, date range, per-column null counts).
    """
    hourly_vars = hourly_vars or DEFAULT_HOURLY_VARS

    if spatial_mode == "quad":
        strategy = {"mode": "quad", "points": _compute_grid_points(latitude, longitude)}
    elif spatial_mode == "single":
        corners = _compute_grid_points(latitude, longitude)
        nearest = min(corners, key=lambda c: _haversine_km(latitude, longitude, c[0], c[1]))
        strategy = {"mode": "single", "points": [nearest]}
    else:
        strategy = _select_fetch_strategy(latitude, longitude)

    weather = _fetch_and_average(
        OPEN_METEO_ARCHIVE_URL,
        points=strategy["points"],
        start_date=start_date,
        end_date=end_date,
        hourly_vars=hourly_vars,
        timezone=timezone,
        timeout_s=timeout_s,
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    weather.to_csv(output_path, index=False)
    missing = {col: int(weather[col].isna().sum()) for col in hourly_vars}
    metadata_path = _write_weather_metadata(
        output_path,
        api_url=OPEN_METEO_ARCHIVE_URL,
        source="historical_weather",
        latitude=latitude,
        longitude=longitude,
        start_date=start_date,
        end_date=end_date,
        timezone=timezone,
        hourly_vars=hourly_vars,
        spatial_mode=strategy["mode"],
        points=strategy["points"],
        rows=int(len(weather)),
        missing=missing,
    )

    return {
        "weather_path": str(output_path),
        "metadata_path": str(metadata_path),
        "spatial_mode": strategy["mode"],
        "rows": int(len(weather)),
        "start": str(weather["datetime"].min()),
        "end": str(weather["datetime"].max()),
        "missing": missing,
    }


def fetch_open_meteo_nwp(
    *,
    latitude: float,
    longitude: float,
    start_date: str,
    end_date: str,
    output_path: str | Path,
    timezone: str = "UTC",
    hourly_vars: list[str] | None = None,
    model: str = "ecmwf_ifs",
    spatial_mode: str = "auto",
    timeout_s: int = 120,
) -> dict[str, object]:
    """Fetch a valid-time NWP source series from Open-Meteo.

    The Historical Forecast API returns a continuous valid-time series. The
    training builder joins it by target valid time and records that the input
    has no per-issue forecast-run fields. Issued forecast records remain an
    optional future input mode and must not be fabricated from this series.

    Returns a small summary dict (row count, date range, per-column null counts).
    """
    hourly_vars = hourly_vars or DEFAULT_HOURLY_VARS

    if spatial_mode == "quad":
        strategy = {"mode": "quad", "points": _compute_grid_points(latitude, longitude)}
    elif spatial_mode == "single":
        corners = _compute_grid_points(latitude, longitude)
        nearest = min(corners, key=lambda c: _haversine_km(latitude, longitude, c[0], c[1]))
        strategy = {"mode": "single", "points": [nearest]}
    else:
        strategy = _select_fetch_strategy(latitude, longitude)

    weather = _fetch_and_average(
        OPEN_METEO_FORECAST_URL,
        points=strategy["points"],
        start_date=start_date,
        end_date=end_date,
        hourly_vars=hourly_vars,
        timezone=timezone,
        extra_params={"models": model},
        timeout_s=timeout_s,
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    weather.to_csv(output_path, index=False)
    missing = {col: int(weather[col].isna().sum()) for col in hourly_vars}
    metadata_path = _write_weather_metadata(
        output_path,
        api_url=OPEN_METEO_FORECAST_URL,
        source="historical_forecast",
        latitude=latitude,
        longitude=longitude,
        start_date=start_date,
        end_date=end_date,
        timezone=timezone,
        hourly_vars=hourly_vars,
        spatial_mode=strategy["mode"],
        points=strategy["points"],
        rows=int(len(weather)),
        missing=missing,
        model=model,
        temporal_availability={
            "record_shape": "valid_time_series",
            "source_identity": "independent_historical_forecast_api_request",
            "byte_equality_with_weather_obs": "allowed_not_leakage_evidence",
            "issued_fields_available": False,
            "training_input_contract": "accepted_valid_time_series",
            "join_keys": ["target_time"],
            "issued_forecast_contract": "optional_future_replay_mode",
        },
    )

    return {
        "weather_path": str(output_path),
        "metadata_path": str(metadata_path),
        "spatial_mode": strategy["mode"],
        "nwp_model": model,
        "rows": int(len(weather)),
        "start": str(weather["datetime"].min()),
        "end": str(weather["datetime"].max()),
        "missing": missing,
        "issued_forecast_contract": "optional_future_replay_mode",
    }
