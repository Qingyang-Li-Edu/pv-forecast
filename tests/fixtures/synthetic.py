"""Synthetic raw-data fixtures for data-builder smoke tests."""

from __future__ import annotations

import io
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

LATITUDE = 30.16955831
LONGITUDE = 120.1851984
ALTITUDE_M = 70.0
TIMEZONE = "Asia/Shanghai"
CAPACITY_KW = 100.0

START_DATE = "2026-01-01"
N_DAYS = 6
TEST_DATE = "2026-01-06"

WEATHER_HOURLY_COLUMNS = [
    "cloud_cover",
    "cloud_cover_low",
    "cloud_cover_mid",
    "cloud_cover_high",
    "shortwave_radiation",
    "direct_normal_irradiance",
    "diffuse_radiation",
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
]


def write_synthetic_pv_csv(path: Path) -> None:
    timestamps = pd.date_range(START_DATE, periods=N_DAYS * 24 * 60, freq="1min")
    hour = np.asarray(timestamps.hour + timestamps.minute / 60.0, dtype=np.float64)
    daylight = np.clip(np.sin(np.pi * (hour - 6) / 12.0), 0.0, None)
    rng = np.random.default_rng(42)
    power = CAPACITY_KW * daylight * (0.7 + 0.2 * rng.random(len(timestamps)))
    power[daylight <= 0] = 0.0
    frame = pd.DataFrame({"timestamp": timestamps.strftime("%m/%d/%Y %H:%M"), "pv_power_kw": power})
    frame.to_csv(path, index=False)


def write_synthetic_weather_csv(path: Path) -> None:
    timestamps = pd.date_range(START_DATE, periods=N_DAYS * 24, freq="1h")
    rng = np.random.default_rng(7)
    frame = pd.DataFrame({"datetime": timestamps})
    frame["cloud_cover"] = rng.uniform(0, 100, len(timestamps))
    frame["cloud_cover_low"] = rng.uniform(0, 100, len(timestamps))
    frame["cloud_cover_mid"] = rng.uniform(0, 100, len(timestamps))
    frame["cloud_cover_high"] = rng.uniform(0, 100, len(timestamps))
    frame["shortwave_radiation"] = rng.uniform(0, 900, len(timestamps))
    frame["direct_radiation"] = rng.uniform(0, 800, len(timestamps))
    frame["direct_normal_irradiance"] = rng.uniform(0, 800, len(timestamps))
    frame["diffuse_radiation"] = rng.uniform(0, 300, len(timestamps))
    frame["temperature_2m"] = rng.uniform(10, 25, len(timestamps))
    frame["relative_humidity_2m"] = rng.uniform(30, 90, len(timestamps))
    frame["wind_speed_10m"] = rng.uniform(0, 6, len(timestamps))
    frame.to_csv(path, index=False)


def write_synthetic_weather_labels_csv(path: Path) -> None:
    dates = pd.date_range(START_DATE, periods=N_DAYS, freq="1D")
    frame = pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "weather_class": ["sunny"] * N_DAYS})
    frame.to_csv(path, index=False)


def write_hangyan_algo_tar(
    batch_dir: Path,
    folder_name: str,
    date: str,
    power_values: list[float],
) -> Path:
    folder = batch_dir / folder_name
    folder.mkdir(parents=True, exist_ok=True)
    log_text = "".join(
        f"[{date} 06:{minute:02d}:01.000]NB_2 Name:inverter ESN:test P={power:.6f}\n"
        for minute, power in enumerate(power_values)
    )

    archive_path = folder / "06.tar.gz"
    with tarfile.open(archive_path, mode="w:gz") as archive:
        payload = log_text.encode("utf-8")
        info = tarfile.TarInfo(name="06/algo.log")
        info.size = len(payload)
        archive.addfile(info, io.BytesIO(payload))
    return archive_path


def base_site_and_time_cfg() -> dict:
    return {
        "project": {"name": "test_site", "timezone": TIMEZONE, "random_seed": 42},
        "site": {"latitude": LATITUDE, "longitude": LONGITUDE, "altitude_m": ALTITUDE_M, "capacity_kw": CAPACITY_KW},
        "clear_sky": {"model": "ineichen", "gate_threshold_kw": 0.5, "csi_clip_max": 1.5, "pred_csi_clip_max": 1.25},
        "split": {"test_dates": {"all": [TEST_DATE]}},
    }
