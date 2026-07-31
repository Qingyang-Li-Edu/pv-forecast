from __future__ import annotations

from datetime import timedelta
import json
import os
from pathlib import Path

import pandas as pd
import pytest

from solar_power_forecast.configs import DatasetBuildConfig
from solar_power_forecast.data.weather_download import _select_fetch_strategy


ROOT = Path(__file__).resolve().parents[2]
_CANDIDATE_DATA_ROOT_ENV = "SOLAR_DATA_ROOT"
_HISTORICAL_WEATHER_API_URL = "https://archive-api.open-meteo.com/v1/archive"
_HISTORICAL_FORECAST_API_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
_EXPECTED_HOURLY_VARIABLES = (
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
)
_WEATHER_CASES = (
    ("hangyan", "weather_obs", "historical_weather", _HISTORICAL_WEATHER_API_URL, None, "2026-02-20", "2026-05-10", 1_920),
    ("hangyan", "weather_nwp", "historical_forecast", _HISTORICAL_FORECAST_API_URL, "ecmwf_ifs", "2026-02-20", "2026-05-10", 1_920),
    ("stanford", "weather_obs", "historical_weather", _HISTORICAL_WEATHER_API_URL, None, "2017-03-09", "2019-12-31", 24_672),
    ("stanford", "weather_nwp", "historical_forecast", _HISTORICAL_FORECAST_API_URL, "ecmwf_ifs", "2017-03-09", "2019-12-31", 24_672),
)

pytestmark = [
    pytest.mark.external_data,
    pytest.mark.skipif(
        os.getenv("RUN_EXTERNAL_DATA_TESTS") != "1",
        reason="set RUN_EXTERNAL_DATA_TESTS=1 with a candidate SOLAR_DATA_ROOT",
    ),
]


def _candidate_data_root() -> Path:
    configured_root = os.getenv(_CANDIDATE_DATA_ROOT_ENV)
    if not configured_root:
        pytest.fail(f"{_CANDIDATE_DATA_ROOT_ENV} is required when RUN_EXTERNAL_DATA_TESTS=1")

    data_root = Path(configured_root).resolve()
    assert data_root != (ROOT / "data").resolve(), "weather provenance validation requires an isolated candidate data root"
    return data_root


def _site_config(site: str) -> dict:
    config_path = ROOT / "configs" / "dataset_build" / f"{site}_single_point.yaml"
    return DatasetBuildConfig.from_yaml(config_path).raw


def _assert_grid_points_match_site(metadata: dict, site_config: dict) -> None:
    site = site_config["site"]
    expected_strategy = _select_fetch_strategy(float(site["latitude"]), float(site["longitude"]))
    assert metadata["spatial_mode"] == expected_strategy["mode"]

    actual_points = metadata["grid_points"]
    expected_points = expected_strategy["points"]
    assert len(actual_points) == len(expected_points)
    for actual, (latitude, longitude) in zip(actual_points, expected_points, strict=True):
        assert set(actual) == {"latitude", "longitude"}
        assert float(actual["latitude"]) == pytest.approx(latitude)
        assert float(actual["longitude"]) == pytest.approx(longitude)


@pytest.mark.parametrize(
    ("site", "weather_name", "expected_source", "expected_api_url", "expected_model", "expected_start", "expected_end", "expected_rows"),
    _WEATHER_CASES,
)
def test_candidate_weather_csv_matches_open_meteo_provenance(
    site: str,
    weather_name: str,
    expected_source: str,
    expected_api_url: str,
    expected_model: str | None,
    expected_start: str,
    expected_end: str,
    expected_rows: int,
) -> None:
    data_root = _candidate_data_root()
    source_dir = data_root / site / "source"
    csv_path = source_dir / f"{weather_name}.csv"
    metadata_path = source_dir / f"{weather_name}.meta.json"

    assert csv_path.is_file(), f"missing candidate weather CSV: {csv_path}"
    assert metadata_path.is_file(), f"missing candidate weather metadata: {metadata_path}"

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    frame = pd.read_csv(csv_path, parse_dates=["datetime"])

    assert metadata["source"] == expected_source
    assert metadata["api_url"] == expected_api_url
    assert metadata["model"] == expected_model
    assert metadata["start_date"] == expected_start
    assert metadata["end_date"] == expected_end
    assert metadata["rows"] == expected_rows

    site_config = _site_config(site)
    site_metadata = metadata["site"]
    assert float(site_metadata["latitude"]) == pytest.approx(site_config["site"]["latitude"])
    assert float(site_metadata["longitude"]) == pytest.approx(site_config["site"]["longitude"])
    assert metadata["timezone"] == site_config["project"]["timezone"]
    _assert_grid_points_match_site(metadata, site_config)

    requested_at_utc = pd.Timestamp(metadata["requested_at_utc"])
    assert requested_at_utc.tzinfo is not None
    assert requested_at_utc.utcoffset() == timedelta(0)

    assert tuple(metadata["hourly_variables"]) == _EXPECTED_HOURLY_VARIABLES
    expected_columns = ["datetime", *_EXPECTED_HOURLY_VARIABLES]
    assert list(frame.columns) == expected_columns
    assert len(frame) == metadata["rows"] == expected_rows

    start = pd.Timestamp(expected_start)
    end = pd.Timestamp(expected_end) + pd.Timedelta(hours=23)
    assert frame["datetime"].min() == start
    assert frame["datetime"].max() == end
    assert frame["datetime"].is_monotonic_increasing
    assert not frame["datetime"].duplicated().any()
    assert frame["datetime"].diff().iloc[1:].eq(pd.Timedelta(hours=1)).all()

    missing = metadata["missing"]
    assert set(missing) == set(_EXPECTED_HOURLY_VARIABLES)
    expected_missing = {column: 0 for column in _EXPECTED_HOURLY_VARIABLES}
    metadata_missing = {column: int(count) for column, count in missing.items()}
    actual_missing = {column: int(frame[column].isna().sum()) for column in _EXPECTED_HOURLY_VARIABLES}
    assert metadata_missing == expected_missing
    assert actual_missing == expected_missing
