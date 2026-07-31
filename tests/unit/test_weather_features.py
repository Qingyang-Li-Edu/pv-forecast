from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from solar_power_forecast.data.weather_features import (
    attach_causal_issue_weather_lags,
    load_raw_weather,
)


def _write_weather(path: Path, timestamps: list[str], shortwave: list[float]) -> None:
    weather = pd.DataFrame(
        {
            "datetime": timestamps,
            "shortwave_radiation": shortwave,
        }
    )
    for column in [
        "direct_normal_irradiance",
        "diffuse_radiation",
        "cloud_cover",
        "cloud_cover_low",
        "cloud_cover_mid",
        "cloud_cover_high",
        "temperature_2m",
        "relative_humidity_2m",
    ]:
        weather[column] = 1.0
    weather.to_csv(path, index=False)


def test_load_raw_weather_keeps_only_source_timestamps(tmp_path: Path) -> None:
    weather_path = tmp_path / "weather.csv"
    _write_weather(
        weather_path,
        ["2026-01-01 08:00", "2026-01-01 09:00"],
        [10.0, 90.0],
    )

    weather = load_raw_weather(weather_path)

    assert weather["datetime"].tolist() == [
        pd.Timestamp("2026-01-01 08:00"),
        pd.Timestamp("2026-01-01 09:00"),
    ]
    assert pd.Timestamp("2026-01-01 08:15") not in set(weather["datetime"])


def test_issue_weather_lookup_never_uses_later_source_value_at_non_grid_time(tmp_path: Path) -> None:
    weather_path = tmp_path / "weather.csv"
    _write_weather(
        weather_path,
        ["2026-01-01 08:00", "2026-01-01 09:00"],
        [10.0, 90.0],
    )
    samples = pd.DataFrame(
        {
            "issue_time": [
                "2026-01-01 08:30",
                "2026-01-01 08:59",
                "2026-01-01 09:00",
                "2026-01-01 09:30",
            ]
        }
    )

    result = attach_causal_issue_weather_lags(samples, load_raw_weather(weather_path))

    assert result["weather_shortwave_radiation_lag_0h"].tolist() == [10.0, 10.0, 90.0, 90.0]
    assert result.loc[3, "weather_shortwave_radiation_lag_1h"] == pytest.approx(10.0)


def test_issue_weather_lookup_preserves_missing_latest_source_and_start_boundary(tmp_path: Path) -> None:
    weather_path = tmp_path / "weather.csv"
    _write_weather(
        weather_path,
        ["2026-01-01 07:00", "2026-01-01 08:00", "2026-01-01 09:00"],
        [7.0, np.nan, 9.0],
    )
    samples = pd.DataFrame(
        {
            "issue_time": [
                "2026-01-01 06:59",
                "2026-01-01 07:30",
                "2026-01-01 08:00",
                "2026-01-01 08:30",
                "2026-01-01 09:00",
            ]
        }
    )

    result = attach_causal_issue_weather_lags(samples, load_raw_weather(weather_path))
    values = result["weather_shortwave_radiation_lag_0h"].tolist()

    assert pd.isna(values[0])
    assert values[1] == pytest.approx(7.0)
    assert pd.isna(values[2])
    assert pd.isna(values[3])
    assert values[4] == pytest.approx(9.0)
