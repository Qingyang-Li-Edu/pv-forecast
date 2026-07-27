"""Tests for Hangyan PV algo.log parsing."""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import pandas as pd
import pytest

from solar_power_forecast.data.ingest.hangyan_pv import (
    _extract_records,
    _parse_hour_tar,
    _NB2_RE,
    merge_into_master,
    parse_batch,
)
from solar_power_forecast.data.ingest.report import write_json_summary
from solar_power_forecast.data.ingest.stanford_pv import ingest_stanford_pv


SAMPLE_LOG = (
    "[2026-05-01 00:39:28.471]Inverter_2 P Send 100.000000\n"
    "[2026-05-01 00:40:01.029]NB_2 Name:逆变器110K ESN:NBQPLKJ110_2 P=12.500000\n"
    "[2026-05-01 00:40:03.111]NB_2 Name:逆变器110K ESN:NBQPLKJ110_2 P=13.200000\n"
    "[2026-05-01 00:40:05.222]NB_1 Name:逆变器55K ESN:NBQPLKJ055_1 P=5.000000\n"
    "[2026-05-01 00:40:07.333]NB_2 Name:逆变器110K ESN:NBQPLKJ110_2 P=14.000000\n"
)


def test_extract_records_nb2():
    records = _extract_records(SAMPLE_LOG, _NB2_RE)
    assert len(records) == 3
    assert records[0] == ("2026-05-01 00:40:01", 12.5)
    assert records[1] == ("2026-05-01 00:40:03", 13.2)
    assert records[2] == ("2026-05-01 00:40:07", 14.0)


def _make_tar_gz(log_content: str) -> bytes:
    """Create an in-memory tar.gz with a single algo.log file."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        log_bytes = log_content.encode("utf-8")
        info = tarfile.TarInfo(name="00/algo.log")
        info.size = len(log_bytes)
        tf.addfile(info, io.BytesIO(log_bytes))
    return buf.getvalue()


def test_parse_hour_tar():
    tar_bytes = _make_tar_gz(SAMPLE_LOG)
    records = _parse_hour_tar(tar_bytes, _NB2_RE)
    assert len(records) == 3
    assert records[0][1] == 12.5


def test_merge_into_master_creates_new(tmp_path):
    master_path = tmp_path / "pv_all.csv"
    new_days = {
        "2026-05-01": pd.DataFrame({
            "timestamp": pd.date_range("2026-05-01 06:00", periods=60, freq="1min"),
            "pv_power_kw": range(60),
        }),
    }
    merged, added = merge_into_master(new_days, master_path)
    assert len(merged) == 60
    assert added == ["2026-05-01"]


def test_merge_into_master_skips_existing(tmp_path):
    master_path = tmp_path / "pv_all.csv"
    existing = pd.DataFrame({
        "timestamp": pd.date_range("2026-05-01 06:00", periods=10, freq="1min"),
        "pv_power_kw": range(10),
    })
    existing.to_csv(master_path, index=False)

    new_days = {
        "2026-05-01": pd.DataFrame({
            "timestamp": pd.date_range("2026-05-01 06:00", periods=60, freq="1min"),
            "pv_power_kw": range(60),
        }),
        "2026-05-02": pd.DataFrame({
            "timestamp": pd.date_range("2026-05-02 06:00", periods=60, freq="1min"),
            "pv_power_kw": range(60),
        }),
    }
    merged, added = merge_into_master(new_days, master_path)
    assert "2026-05-01" not in added
    assert "2026-05-02" in added


def test_parse_batch_with_tar_fixtures(tmp_path):
    """Integration test using in-memory tar.gz fixtures."""
    batch_dir = tmp_path / "batch"
    folder = batch_dir / "01"
    folder.mkdir(parents=True)

    tar_bytes = _make_tar_gz(SAMPLE_LOG)
    (folder / "00.tar.gz").write_bytes(tar_bytes)

    results = parse_batch(batch_dir, field="NB_2", resample_freq="1min")
    assert "2026-05-01" in results
    df = results["2026-05-01"]
    assert not df.empty
    assert "timestamp" in df.columns
    assert "pv_power_kw" in df.columns


def test_write_json_summary(tmp_path):
    ingest = {
        "pv": {"rows": 1000, "days": 10},
        "weather": {"rows": 240},
    }
    path = write_json_summary("hangyan", ingest, output_dir=tmp_path)

    assert path.exists()
    data = json.loads(path.read_text())
    assert data["site"] == "hangyan"
    assert data["stages"]["ingest"]["pv"]["rows"] == 1000


def _make_yearly_csv(path: Path, year: int, rows: int = 100) -> None:
    ts = pd.date_range(f"{year}-06-01", periods=rows, freq="1min")
    frame = pd.DataFrame(
        {
            "Date": ts.strftime("%m/%d/%Y %H:%M"),
            "Huang_E4102_kW": range(rows),
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def test_ingest_stanford_pv(tmp_path):
    raw_root = tmp_path / "raw"
    pv_dir = raw_root / "stanford" / "pv"
    for year in (2017, 2018, 2019):
        _make_yearly_csv(pv_dir / f"{year}_pv_raw.csv", year)

    data_root = tmp_path / "data"
    cfg = {
        "raw_data": {
            "root": str(raw_root),
            "pv": {
                "type": "yearly_csv",
                "path": "stanford/pv",
                "files": ["2017_pv_raw.csv", "2018_pv_raw.csv", "2019_pv_raw.csv"],
                "source_columns": {"timestamp": "Date", "power": "Huang_E4102_kW"},
                "resample_freq": "1min",
            },
        },
        "output": {"pv": "stanford/raw/pv_all.csv"},
    }

    result = ingest_stanford_pv(cfg, data_root=data_root)
    assert result["rows"] == 300
    assert result["days"] == 3

    out = pd.read_csv(data_root / "stanford/raw/pv_all.csv")
    assert list(out.columns) == ["timestamp", "pv_power_kw"]
    assert len(out) == 300


def test_ingest_stanford_pv_clips_negative_values(tmp_path):
    raw_root = tmp_path / "raw"
    pv_dir = raw_root / "stanford" / "pv"
    pv_dir.mkdir(parents=True)

    ts = pd.date_range("2017-06-01", periods=10, freq="1min")
    frame = pd.DataFrame(
        {
            "Date": ts.strftime("%m/%d/%Y %H:%M"),
            "Huang_E4102_kW": [-5.0] * 10,
        }
    )
    frame.to_csv(pv_dir / "2017_pv_raw.csv", index=False)

    data_root = tmp_path / "data"
    cfg = {
        "raw_data": {
            "root": str(raw_root),
            "pv": {
                "type": "yearly_csv",
                "path": "stanford/pv",
                "files": ["2017_pv_raw.csv"],
                "source_columns": {"timestamp": "Date", "power": "Huang_E4102_kW"},
            },
        },
        "output": {"pv": "stanford/raw/pv_all.csv"},
    }

    ingest_stanford_pv(cfg, data_root=data_root)
    out = pd.read_csv(data_root / "stanford/raw/pv_all.csv")
    assert (out["pv_power_kw"] >= 0).all()
