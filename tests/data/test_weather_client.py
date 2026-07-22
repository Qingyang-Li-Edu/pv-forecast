from __future__ import annotations

from pathlib import Path

import pandas as pd

from solar_power_forecast.data.weather_client import fetch_open_meteo_archive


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
            "time": [t.isoformat() for t in times],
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
