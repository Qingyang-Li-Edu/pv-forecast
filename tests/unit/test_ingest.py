"""Tests for Hangyan PV algo.log parsing."""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
import zipfile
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


def test_extract_records_preserves_explicit_nan_power():
    records = _extract_records(
        "[2026-05-01 00:40:01.029]NB_2 Name:inverter P=NaN\n",
        _NB2_RE,
    )

    assert records[0][0] == "2026-05-01 00:40:01"
    assert pd.isna(records[0][1])


def _make_tar_gz(log_content: str) -> bytes:
    """Create an in-memory tar.gz with a single algo.log file."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        log_bytes = log_content.encode("utf-8")
        info = tarfile.TarInfo(name="00/algo.log")
        info.size = len(log_bytes)
        tf.addfile(info, io.BytesIO(log_bytes))
    return buf.getvalue()


def _tree_digest(root: Path) -> str:
    """Return a stable digest of a raw batch directory's paths and content."""
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        if path.is_file():
            digest.update(path.read_bytes())
    return digest.hexdigest()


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


def test_merge_into_master_updates_existing_date(tmp_path):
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
    assert len(merged) == 120


def test_merge_into_master_fills_missing_minutes_on_existing_date(tmp_path):
    master_path = tmp_path / "pv_all.csv"
    pd.DataFrame(
        {
            "timestamp": ["2026-05-01 06:00:00"],
            "pv_power_kw": [10.0],
        }
    ).to_csv(master_path, index=False)

    new_days = {
        "2026-05-01": pd.DataFrame(
            {
                "timestamp": pd.to_datetime(
                    ["2026-05-01 06:00:00", "2026-05-01 06:01:00"]
                ),
                "pv_power_kw": [12.0, 13.0],
            }
        )
    }

    merged, added = merge_into_master(new_days, master_path)

    assert added == []
    assert merged["pv_power_kw"].tolist() == [12.0, 13.0]


def test_parse_batch_with_tar_fixtures(tmp_path):
    """Integration test using in-memory tar.gz fixtures."""
    batch_dir = tmp_path / "batch"
    folder = batch_dir / "01"
    folder.mkdir(parents=True)

    tar_bytes = _make_tar_gz(SAMPLE_LOG)
    (folder / "00.tar.gz").write_bytes(tar_bytes)

    results = parse_batch(batch_dir, field="NB_2", snap_freq="1min")
    assert "2026-05-01" in results
    df = results["2026-05-01"]
    assert not df.empty
    assert "timestamp" in df.columns
    assert "pv_power_kw" in df.columns


def test_parse_batch_keeps_timestamp_for_explicit_nan_power(tmp_path):
    batch_dir = tmp_path / "batch"
    folder = batch_dir / "01"
    folder.mkdir(parents=True)
    (folder / "00.tar.gz").write_bytes(
        _make_tar_gz(
            "[2026-05-01 00:00:01.000]NB_2 Name:inverter P=nan\n"
            "[2026-05-01 00:01:01.000]NB_2 Name:inverter P=12.500000\n"
        )
    )

    frame = parse_batch(batch_dir, field="NB_2", snap_freq="1min")["2026-05-01"]

    assert frame["timestamp"].tolist() == pd.to_datetime(
        ["2026-05-01 00:00:00", "2026-05-01 00:01:00"]
    ).tolist()
    assert pd.isna(frame.loc[0, "pv_power_kw"])
    assert frame.loc[1, "pv_power_kw"] == 12.5


def test_parse_batch_reads_zip_and_groups_by_record_date(tmp_path):
    batch_dir = tmp_path / "batch"
    batch_dir.mkdir()
    log_text = (
        "[2026-05-01 23:58:01.000]NB_2 Name:inverter ESN:test P=10.000000\n"
        "[2026-05-02 00:01:01.000]NB_2 Name:inverter ESN:test P=20.000000\n"
    )
    with zipfile.ZipFile(batch_dir / "batch.zip", mode="w") as archive:
        archive.writestr("raw/01/23.tar.gz", _make_tar_gz(log_text))

    results = parse_batch(batch_dir, field="NB_2", snap_freq="1min")

    assert sorted(results) == ["2026-05-01", "2026-05-02"]
    assert results["2026-05-01"]["pv_power_kw"].tolist() == [10.0]
    assert results["2026-05-02"]["pv_power_kw"].tolist() == [20.0]


def test_parse_batch_deduplicates_archives_by_timestamp(tmp_path):
    batch_dir = tmp_path / "batch"
    batch_dir.mkdir()
    tar_bytes = _make_tar_gz(SAMPLE_LOG)
    for zip_name in ("first.zip", "second.zip"):
        with zipfile.ZipFile(batch_dir / zip_name, mode="w") as archive:
            archive.writestr("01/00.tar.gz", tar_bytes)

    results = parse_batch(batch_dir, field="NB_2", snap_freq="1min")

    assert len(results["2026-05-01"]) == 1
    assert results["2026-05-01"]["pv_power_kw"].tolist() == [14.0]


def test_parse_batch_reads_direct_algo_log_from_zip(tmp_path):
    batch_dir = tmp_path / "batch"
    batch_dir.mkdir()
    with zipfile.ZipFile(batch_dir / "batch.zip", mode="w") as archive:
        archive.writestr(
            "11/15/algo.log",
            "[2026-05-11 15:00:01.000]NB_2 Name:inverter ESN:test P=12.000000\n",
        )

    results = parse_batch(batch_dir, field="NB_2", snap_freq="1min")

    assert results["2026-05-11"]["pv_power_kw"].tolist() == [12.0]


def test_parse_batch_prefers_hour_tar_over_direct_zip_log(tmp_path):
    batch_dir = tmp_path / "batch"
    batch_dir.mkdir()
    timestamp = "[2026-05-11 15:00:01.000]NB_2 Name:inverter ESN:test P="
    with zipfile.ZipFile(batch_dir / "batch.zip", mode="w") as archive:
        archive.writestr("11/15.tar.gz", _make_tar_gz(f"{timestamp}20.000000\n"))
        archive.writestr(
            "11/15/algo.log",
            f"{timestamp}99.000000\n",
        )
        archive.writestr(
            "11/16/algo.log",
            "[2026-05-11 16:00:01.000]NB_2 Name:inverter ESN:test P=18.000000\n",
        )

    results = parse_batch(batch_dir, field="NB_2", snap_freq="1min")

    assert results["2026-05-11"]["pv_power_kw"].tolist() == [20.0, 18.0]


def test_parse_batch_prefers_top_archive_over_child_archive_per_minute(tmp_path):
    batch_dir = tmp_path / "batch"
    day_dir = batch_dir / "02.20"
    hour_dir = day_dir / "15"
    hour_dir.mkdir(parents=True)
    day_dir.joinpath("15.tar.gz").write_bytes(
        _make_tar_gz(
            "[2026-02-20 15:00:01.000]NB_2 Name:inverter ESN:test P=20.000000\n"
            "[2026-02-20 15:02:01.000]NB_2 Name:inverter ESN:test P=22.000000\n"
        )
    )
    hour_dir.joinpath("00.tar.gz").write_bytes(
        _make_tar_gz(
            "[2026-02-20 15:00:01.000]NB_2 Name:inverter ESN:test P=99.000000\n"
            "[2026-02-20 15:01:01.000]NB_2 Name:inverter ESN:test P=18.000000\n"
        )
    )

    frame = parse_batch(batch_dir, field="NB_2", snap_freq="1min")["2026-02-20"]

    assert frame["timestamp"].tolist() == pd.to_datetime(
        ["2026-02-20 15:00:00", "2026-02-20 15:01:00", "2026-02-20 15:02:00"]
    ).tolist()
    assert frame["pv_power_kw"].tolist() == [20.0, 18.0, 22.0]


def test_parse_batch_zip_hierarchy_matches_expanded_directory(tmp_path):
    expanded_batch = tmp_path / "expanded"
    day_dir = expanded_batch / "02.20"
    hour_dir = day_dir / "15"
    hour_dir.mkdir(parents=True)
    top_archive = _make_tar_gz(
        "[2026-02-20 15:00:01.000]NB_2 Name:inverter ESN:test P=20.000000\n"
        "[2026-02-20 15:02:01.000]NB_2 Name:inverter ESN:test P=22.000000\n"
    )
    child_archive = _make_tar_gz(
        "[2026-02-20 15:00:01.000]NB_2 Name:inverter ESN:test P=99.000000\n"
        "[2026-02-20 15:01:01.000]NB_2 Name:inverter ESN:test P=18.000000\n"
    )
    day_dir.joinpath("15.tar.gz").write_bytes(top_archive)
    hour_dir.joinpath("00.tar.gz").write_bytes(child_archive)

    zip_batch = tmp_path / "batch.zip"
    with zipfile.ZipFile(zip_batch, mode="w") as archive:
        archive.writestr("02.20/15.tar.gz", top_archive)
        archive.writestr("02.20/15/00.tar.gz", child_archive)

    expanded = parse_batch(expanded_batch, field="NB_2", snap_freq="1min")
    zipped = parse_batch(zip_batch, field="NB_2", snap_freq="1min")

    assert list(zipped) == list(expanded) == ["2026-02-20"]
    pd.testing.assert_frame_equal(zipped["2026-02-20"], expanded["2026-02-20"])


def test_parse_batch_applies_date_bounds_after_minute_rounding(tmp_path):
    batch_dir = tmp_path / "batch"
    day_dir = batch_dir / "02.20"
    day_dir.mkdir(parents=True)
    day_dir.joinpath("15.tar.gz").write_bytes(
        _make_tar_gz(
            "[2026-02-19 23:58:29.000]NB_2 Name:inverter ESN:test P=1.000000\n"
            "[2026-02-19 23:59:31.000]NB_2 Name:inverter ESN:test P=10.000000\n"
            "[2026-02-20 00:00:31.000]NB_2 Name:inverter ESN:test P=20.000000\n"
            "[2026-02-20 23:58:31.000]NB_2 Name:inverter ESN:test P=30.000000\n"
            "[2026-02-20 23:59:31.000]NB_2 Name:inverter ESN:test P=99.000000\n"
        )
    )

    results = parse_batch(
        batch_dir,
        field="NB_2",
        snap_freq="1min",
        start_date="2026-02-20",
        end_date="2026-02-20",
    )

    assert list(results) == ["2026-02-20"]
    assert results["2026-02-20"]["timestamp"].tolist() == pd.to_datetime(
        ["2026-02-20 00:00:00", "2026-02-20 00:01:00", "2026-02-20 23:59:00"]
    ).tolist()
    assert results["2026-02-20"]["pv_power_kw"].tolist() == [10.0, 20.0, 30.0]


def test_parse_batch_does_not_modify_raw_batch_directory(tmp_path):
    batch_dir = tmp_path / "batch"
    day_dir = batch_dir / "02.20"
    hour_dir = day_dir / "15"
    hour_dir.mkdir(parents=True)
    day_dir.joinpath("15.tar.gz").write_bytes(
        _make_tar_gz(
            "[2026-02-20 15:00:01.000]NB_2 Name:inverter ESN:test P=20.000000\n"
        )
    )
    hour_dir.joinpath("00.tar.gz").write_bytes(
        _make_tar_gz(
            "[2026-02-20 15:01:01.000]NB_2 Name:inverter ESN:test P=18.000000\n"
        )
    )

    before = _tree_digest(batch_dir)
    parse_batch(batch_dir, field="NB_2", snap_freq="1min")

    assert _tree_digest(batch_dir) == before


def test_parse_batch_ignores_appledouble_tar_without_corrupt_warning(tmp_path, caplog):
    batch_dir = tmp_path / "batch"
    day_dir = batch_dir / "02.20"
    day_dir.mkdir(parents=True)
    (day_dir / "00.tar.gz").write_bytes(
        _make_tar_gz(
            "[2026-02-20 00:00:01.000]NB_2 Name:inverter ESN:test P=10.000000\n"
        )
    )
    (day_dir / "._00.tar.gz").write_bytes(b"not a gzip archive")

    with caplog.at_level("WARNING", logger="solar_power_forecast.data.ingest.hangyan_pv"):
        results = parse_batch(batch_dir, field="NB_2", snap_freq="1min")

    assert results["2026-02-20"]["pv_power_kw"].tolist() == [10.0]
    assert "Skipping corrupt tar" not in caplog.text


def test_parse_batch_filters_records_outside_requested_date_range(tmp_path):
    batch_dir = tmp_path / "batch"
    folder = batch_dir / "01"
    folder.mkdir(parents=True)
    log_text = (
        "[2023-01-01 00:00:01.000]NB_2 Name:inverter ESN:test P=99.000000\n"
        "[2026-05-01 00:00:01.000]NB_2 Name:inverter ESN:test P=10.000000\n"
        "[2026-06-02 00:00:01.000]NB_2 Name:inverter ESN:test P=88.000000\n"
    )
    (folder / "00.tar.gz").write_bytes(_make_tar_gz(log_text))

    results = parse_batch(
        batch_dir,
        field="NB_2",
        snap_freq="1min",
        start_date="2026-02-20",
        end_date="2026-06-01",
    )

    assert list(results) == ["2026-05-01"]


def test_parse_batch_recovers_expanded_hour_without_top_level_archive(tmp_path):
    batch_dir = tmp_path / "batch"
    hour_dir = batch_dir / "02.28" / "11"
    hour_dir.mkdir(parents=True)
    (hour_dir / "algo.log").write_text(
        "[2026-02-28 11:00:01.000]NB_2 Name:inverter ESN:test P=10.000000\n",
        encoding="utf-8",
    )
    (hour_dir / "device.tar.gz").write_bytes(
        _make_tar_gz(
            "[2026-02-28 11:01:01.000]NB_2 Name:inverter ESN:test P=20.000000\n"
        )
    )

    results = parse_batch(batch_dir, field="NB_2", snap_freq="1min")

    frame = results["2026-02-28"]
    assert frame["pv_power_kw"].tolist() == [10.0, 20.0]


def test_parse_batch_keeps_direct_log_minutes_when_top_level_archive_exists(tmp_path):
    batch_dir = tmp_path / "batch"
    day_dir = batch_dir / "02.20"
    hour_dir = day_dir / "15"
    hour_dir.mkdir(parents=True)
    (day_dir / "15.tar.gz").write_bytes(
        _make_tar_gz(
            "[2026-02-20 15:00:01.000]NB_2 Name:inverter ESN:test P=20.000000\n"
        )
    )
    (hour_dir / "algo.log").write_text(
        "[2026-02-20 15:00:01.000]NB_2 Name:inverter ESN:test P=99.000000\n"
        "[2026-02-20 15:01:01.000]NB_2 Name:inverter ESN:test P=18.000000\n",
        encoding="utf-8",
    )

    results = parse_batch(batch_dir, field="NB_2", snap_freq="1min")

    frame = results["2026-02-20"]
    assert frame["pv_power_kw"].tolist() == [20.0, 18.0]


def test_parse_batch_prefers_expanded_tar_over_direct_log_per_timestamp(tmp_path):
    batch_dir = tmp_path / "batch"
    hour_dir = batch_dir / "02.20" / "15"
    hour_dir.mkdir(parents=True)
    hour_dir.joinpath("algo.log").write_text(
        "[2026-02-20 15:00:01.000]NB_2 Name:inverter ESN:test P=99.000000\n",
        encoding="utf-8",
    )
    hour_dir.joinpath("device.tar.gz").write_bytes(
        _make_tar_gz(
            "[2026-02-20 15:00:01.000]NB_2 Name:inverter ESN:test P=20.000000\n"
        )
    )

    results = parse_batch(batch_dir, field="NB_2", snap_freq="1min")

    assert results["2026-02-20"]["pv_power_kw"].tolist() == [20.0]


def test_parse_batch_ignores_macos_metadata_inside_zip(tmp_path, caplog):
    batch_dir = tmp_path / "batch"
    batch_dir.mkdir()
    valid_log = "[2026-02-20 15:00:01.000]NB_2 Name:inverter ESN:test P=20.000000\n"
    with zipfile.ZipFile(batch_dir / "batch.zip", mode="w") as archive:
        archive.writestr("02.20/15.tar.gz", _make_tar_gz(valid_log))
        archive.writestr("._02.20/15.tar.gz", b"not a gzip archive")
        archive.writestr("__MACOSX/02.20/15.tar.gz", b"not a gzip archive")
        archive.writestr(
            "__MACOSX/02.20/15/algo.log",
            "[2026-02-20 15:00:01.000]NB_2 Name:inverter ESN:test P=99.000000\n",
        )

    with caplog.at_level("WARNING", logger="solar_power_forecast.data.ingest.hangyan_pv"):
        results = parse_batch(batch_dir, field="NB_2", snap_freq="1min")

    assert results["2026-02-20"]["pv_power_kw"].tolist() == [20.0]
    assert "Skipping corrupt tar" not in caplog.text


def test_parse_batch_uses_stable_sorted_order_for_same_priority(tmp_path):
    batch_dir = tmp_path / "batch"
    batch_dir.mkdir()
    timestamp = "[2026-02-20 15:00:01.000]NB_2 Name:inverter ESN:test P="
    for zip_name, power in (("a.zip", 10.0), ("b.zip", 20.0)):
        with zipfile.ZipFile(batch_dir / zip_name, mode="w") as archive:
            archive.writestr(
                "02.20/15.tar.gz",
                _make_tar_gz(f"{timestamp}{power:.6f}\n"),
            )

    first = parse_batch(batch_dir, field="NB_2", snap_freq="1min")
    second = parse_batch(batch_dir, field="NB_2", snap_freq="1min")

    pd.testing.assert_frame_equal(first["2026-02-20"], second["2026-02-20"])
    assert first["2026-02-20"]["pv_power_kw"].tolist() == [20.0]


def test_parse_batch_filters_records_from_expanded_direct_log(tmp_path):
    batch_dir = tmp_path / "batch"
    hour_dir = batch_dir / "04.01" / "12"
    hour_dir.mkdir(parents=True)
    (hour_dir / "algo.log").write_text(
        "[2023-04-01 12:00:01.000]NB_2 Name:inverter ESN:test P=99.000000\n"
        "[2026-04-01 12:01:01.000]NB_2 Name:inverter ESN:test P=10.000000\n",
        encoding="utf-8",
    )

    results = parse_batch(
        batch_dir,
        field="NB_2",
        snap_freq="1min",
        start_date="2026-02-20",
        end_date="2026-06-01",
    )

    assert list(results) == ["2026-04-01"]
    assert results["2026-04-01"]["pv_power_kw"].tolist() == [10.0]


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
                "snap_freq": "1min",
            },
        },
        "output": {"pv": "stanford/source/pv.csv"},
    }

    result = ingest_stanford_pv(cfg, data_root=data_root)
    assert result["rows"] == 300
    assert result["days"] == 3

    out = pd.read_csv(data_root / "stanford/source/pv.csv")
    assert list(out.columns) == ["timestamp", "pv_power_kw"]
    assert len(out) == 300


def test_ingest_stanford_pv_honors_inclusive_time_bounds(tmp_path):
    raw_root = tmp_path / "raw"
    pv_dir = raw_root / "stanford" / "pv"
    pv_dir.mkdir(parents=True)
    pd.DataFrame(
        {
            "Date": [
                "03/08/2017 23:59",
                "03/09/2017 00:00",
                "12/31/2019 23:59",
                "01/01/2020 00:00",
            ],
            "Huang_E4102_kW": [1.0, 2.0, 3.0, 4.0],
        }
    ).to_csv(pv_dir / "pv.csv", index=False)

    cfg = {
        "raw_data": {
            "root": str(raw_root),
            "pv": {
                "path": "stanford/pv",
                "files": ["pv.csv"],
                "source_columns": {"timestamp": "Date", "power": "Huang_E4102_kW"},
            },
        },
        "time": {"start": "2017-03-09", "end": "2019-12-31"},
        "output": {"pv": "stanford/source/pv.csv"},
    }

    result = ingest_stanford_pv(cfg, data_root=tmp_path / "data")
    out = pd.read_csv(tmp_path / "data/stanford/source/pv.csv")

    assert result["rows"] == 2
    assert out["timestamp"].tolist() == ["2017-03-09 00:00:00", "2019-12-31 23:59:00"]
    assert out["pv_power_kw"].tolist() == [2.0, 3.0]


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
        "output": {"pv": "stanford/source/pv.csv"},
    }

    ingest_stanford_pv(cfg, data_root=data_root)
    out = pd.read_csv(data_root / "stanford/source/pv.csv")
    assert (out["pv_power_kw"] >= 0).all()
