from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from solar_power_forecast.configs import DatasetBuildConfig
from solar_power_forecast.data import build_day_ahead_dataset, build_ultra_short_dataset
from solar_power_forecast.data.day_ahead_builder import DAY_AHEAD_FEATURES, OPTIONAL_FEATURES
from solar_power_forecast.data.weather_client import fetch_open_meteo_archive

from tests.fixtures.synthetic import (
    N_DAYS,
    base_site_and_time_cfg,
)

ROOT = Path(__file__).resolve().parents[2]
REQUIRED_COLUMNS = {
    "split",
    "issue_time",
    "target_time",
    "horizon_min",
    "target",
    "csi_target",
    "csi_issue",
    "p_clear_target",
    "is_generation_time",
}


def test_build_ultra_short_dataset_without_image_features(
    tmp_path: Path,
    write_synthetic_pv_csv,
    write_synthetic_weather_csv,
    write_synthetic_weather_labels_csv,
):
    pv_path = tmp_path / "pv.csv"
    weather_path = tmp_path / "weather.csv"
    labels_path = tmp_path / "weather_labels.csv"
    write_synthetic_pv_csv(pv_path)
    write_synthetic_weather_csv(weather_path)
    write_synthetic_weather_labels_csv(labels_path)

    cfg = base_site_and_time_cfg()
    cfg["split"]["use_validation"] = False
    cfg["paths"] = {
        "pv_path": str(pv_path),
        "weather_label_path": str(labels_path),
        "weather_source_path": str(weather_path),
        "dataset_path": str(tmp_path / "out" / "dataset.csv"),
        "split_path": str(tmp_path / "out" / "split.json"),
        "feature_manifest_path": str(tmp_path / "out" / "manifest.json"),
    }
    cfg["time"] = {"pv_frequency": "1min", "issue_frequency_minutes": 15, "horizon_minutes": [1, 5, 15]}
    cfg["image"] = {"enabled": False}

    outputs = build_ultra_short_dataset(cfg)

    dataset_path = Path(outputs["dataset_path"])
    assert dataset_path.exists()

    frame = pd.read_csv(dataset_path)
    assert not frame.empty
    assert REQUIRED_COLUMNS.issubset(frame.columns)
    assert not any(col.startswith("cloud_flow_") for col in frame.columns)
    assert set(frame["horizon_min"].unique()).issubset({1, 5, 15})

    manifest_path = Path(outputs["feature_manifest_path"])
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["image_features_enabled"] is False


def test_build_day_ahead_dataset_produces_required_schema(
    tmp_path: Path,
    write_synthetic_pv_csv,
    write_synthetic_weather_csv,
):
    pv_path = tmp_path / "pv.csv"
    weather_path = tmp_path / "weather.csv"
    write_synthetic_pv_csv(pv_path)
    write_synthetic_weather_csv(weather_path)

    cfg = base_site_and_time_cfg()
    cfg["paths"] = {
        "pv_path": str(pv_path),
        "weather_source_path": str(weather_path),
        "weather_extended_path": str(weather_path),
        "dataset_path": str(tmp_path / "out" / "dataset.csv"),
        "feature_manifest_path": str(tmp_path / "out" / "manifest.json"),
    }
    cfg["time"] = {"issue_hours_local": [8, 20], "horizon_minutes": [15, 30, 60]}

    outputs = build_day_ahead_dataset(cfg)

    dataset_path = Path(outputs["dataset_path"])
    assert dataset_path.exists()
    frame = pd.read_csv(dataset_path, parse_dates=["issue_date", "issue_time", "target_time"])
    assert not frame.empty
    assert REQUIRED_COLUMNS.issubset(frame.columns)
    for feature in DAY_AHEAD_FEATURES + OPTIONAL_FEATURES:
        assert feature in frame.columns, f"missing feature column: {feature}"
    assert set(frame["split"].unique()).issubset({"train", "test"})
    assert frame["horizon_min"].isin([15, 30, 60]).all()
    assert frame["issue_date"].dt.normalize().nunique() <= N_DAYS


class _FakeResponse:
    def __init__(self, payload: dict):
        self._payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return self._payload


def test_fetch_open_meteo_archive_writes_csv(tmp_path: Path, monkeypatch):
    hourly_vars = ["shortwave_radiation", "temperature_2m"]
    times = pd.date_range("2026-01-01", periods=48, freq="1h")
    payload = {
        "hourly": {
            "time": [timestamp.isoformat() for timestamp in times],
            "shortwave_radiation": [100.0] * len(times),
            "temperature_2m": [15.0] * len(times),
        }
    }
    captured = {}

    def fake_get(url, params, timeout):
        captured["url"] = url
        captured["params"] = params
        return _FakeResponse(payload)

    monkeypatch.setattr("solar_power_forecast.data.weather_client.requests.get", fake_get)

    output_path = tmp_path / "weather.csv"
    summary = fetch_open_meteo_archive(
        latitude=30.0,
        longitude=120.0,
        start_date="2026-01-01",
        end_date="2026-01-02",
        output_path=output_path,
        hourly_vars=hourly_vars,
    )

    assert output_path.exists()
    assert summary["rows"] == len(times)
    assert captured["params"]["hourly"] == ",".join(hourly_vars)

    frame = pd.read_csv(output_path)
    assert list(frame.columns) == ["datetime", "shortwave_radiation", "temperature_2m"]
    assert len(frame) == len(times)


def test_all_dataset_build_configs_load():
    config_paths = sorted((ROOT / "configs" / "dataset_build").glob("*.yaml"))

    assert len(config_paths) == 10
    for config_path in config_paths:
        config = DatasetBuildConfig.from_yaml(config_path)
        assert config.site_name
