from __future__ import annotations

from pathlib import Path

import pandas as pd

import solar_power_forecast.data.ingest_pipeline as data_pipeline


def test_ingest_does_not_read_legacy_image_parquet(tmp_path: Path, monkeypatch):
    raw_root = tmp_path / "raw"
    raw_root.mkdir()
    (raw_root / "legacy.parquet").write_bytes(b"legacy")
    cfg = {
        "project": {"site": "hangyan"},
        "raw_data": {
            "root": str(raw_root),
            "pv": {"type": "algo_log_archives"},
            "image_features": {"parquet_path": "legacy.parquet"},
        },
        "output": {
            "pv": "hangyan/source/pv.csv",
            "weather": "hangyan/source/weather_obs.csv",
            "weather_labels": "hangyan/source/weather_labels.csv",
            "image_features": "hangyan/cloud/features.csv",
            "summary_dir": "outputs",
        },
    }

    monkeypatch.setattr(data_pipeline, "ingest_hangyan_pv", lambda *_args, **_kwargs: {"rows": 1})
    monkeypatch.setattr(data_pipeline, "_copy_weather", lambda *_args, **_kwargs: {"rows": 0})
    monkeypatch.setattr(data_pipeline, "generate_weather_labels", lambda *_args, **_kwargs: {"days": 0})
    monkeypatch.setattr(data_pipeline, "write_json_summary", lambda *_args, **_kwargs: tmp_path / "summary.json")

    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("legacy parquet must not be read during ingest")

    monkeypatch.setattr(pd, "read_parquet", fail_if_called)

    result = data_pipeline.run_ingest(cfg, data_root=tmp_path / "data")

    assert {"pv", "weather", "weather_labels"}.issubset(set(result))
