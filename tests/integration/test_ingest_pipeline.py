"""End-to-end tests for the ingest CLI."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml
from typer.testing import CliRunner

from solar_power_forecast import cli


def _write_ingest_config(path: Path, raw_root: Path) -> None:
    config = {
        "project": {"site": "hangyan", "timezone": "Asia/Shanghai"},
        "raw_data": {
            "root": str(raw_root),
            "pv": {
                "type": "algo_log_archives",
                "path": "hangyan/pv",
                "field": "NB_2",
                "resample_freq": "1min",
            },
        },
        "site": {
            "latitude": 30.16955831,
            "longitude": 120.1851984,
            "altitude_m": 70.0,
            "capacity_kw": 110.0,
        },
        "clear_sky": {"model": "ineichen", "csi_clip_max": 1.5},
        "output": {
            "pv": "hangyan/raw/pv_all.csv",
            "weather": "hangyan/raw/weather_full.csv",
            "weather_labels": "hangyan/raw/weather_labels_auto.csv",
            "image_features": "hangyan/processed/image_features.csv",
            "summary_dir": "outputs",
        },
    }
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")


def test_ingest_cli_builds_pv_master_and_merges_new_dates(
    tmp_path: Path,
    monkeypatch,
    write_hangyan_algo_tar,
):
    raw_root = tmp_path / "raw"
    data_root = tmp_path / "data"
    config_path = tmp_path / "ingest.yaml"
    first_batch = raw_root / "first_batch"
    second_batch = raw_root / "second_batch"
    _write_ingest_config(config_path, raw_root)
    write_hangyan_algo_tar(first_batch, "01", "2026-05-01", [12.5, 13.5])
    write_hangyan_algo_tar(second_batch, "01", "2026-05-02", [22.5, 23.5])

    monkeypatch.setenv("SOLAR_DATA_ROOT", str(data_root))
    runner = CliRunner()

    first = runner.invoke(cli.app, ["ingest", str(config_path), "--batch", str(first_batch)])
    assert first.exit_code == 0, first.output

    master_path = data_root / "hangyan" / "raw" / "pv_all.csv"
    first_frame = pd.read_csv(master_path)
    assert list(first_frame.columns) == ["timestamp", "pv_power_kw"]
    assert first_frame["pv_power_kw"].tolist() == [12.5, 13.5]

    second = runner.invoke(cli.app, ["ingest", str(config_path), "--batch", str(second_batch)])
    assert second.exit_code == 0, second.output

    merged = pd.read_csv(master_path, parse_dates=["timestamp"])
    assert merged["timestamp"].dt.date.nunique() == 2
    assert merged["timestamp"].is_unique
    assert merged["pv_power_kw"].tolist() == [12.5, 13.5, 22.5, 23.5]

    duplicate = runner.invoke(cli.app, ["ingest", str(config_path), "--batch", str(second_batch)])
    assert duplicate.exit_code == 0, duplicate.output
    assert len(pd.read_csv(master_path)) == len(merged)
