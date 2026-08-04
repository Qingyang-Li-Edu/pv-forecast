from __future__ import annotations

from copy import deepcopy
import fcntl
import json
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

import solar_power_forecast.data.sky_image_features as image_physics
from solar_power_forecast.data.sky_image_features import stream_physical_image_features


def _image_config(tmp_path: Path) -> dict:
    return {
        "project": {"timezone": "Asia/Shanghai"},
        "site": {"latitude": 30.0, "longitude": 120.0, "altitude_m": 10.0},
        "image": {
            "source_dir": str(tmp_path),
            "sample_frequency": "1min",
            "enable_flow": True,
            "workers": 1,
            "flow_max_gap_seconds": 180,
            "flow_width": 16,
            "flow_height": 8,
            "sun_roi_radius_px": 2,
            "fisheye": {"radius_ratio": 0.47, "output_width": 32, "output_height": 16},
        },
    }


def test_stream_physical_image_features_writes_cross_batch_cache(tmp_path: Path):
    first = tmp_path / "2026-05-10_11-20-00.jpg"
    second = tmp_path / "2026-05-10_11-21-00.jpg"
    Image.new("RGB", (48, 48), color=(100, 140, 220)).save(first)
    Image.new("RGB", (48, 48), color=(120, 150, 215)).save(second)
    index = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2026-05-10 11:20:00", "2026-05-10 11:21:00"]),
            "source_path": [str(first), str(second)],
        }
    )
    output = tmp_path / "image_features.csv"

    rows = stream_physical_image_features(
        _image_config(tmp_path),
        image_index=index,
        output_path=output,
        batch_size=1,
    )

    frame = pd.read_csv(output)
    metadata = json.loads(output.with_suffix(".meta.json").read_text(encoding="utf-8"))
    assert rows == 2
    assert frame["timestamp"].tolist() == ["2026-05-10 11:20:00", "2026-05-10 11:21:00"]
    assert frame["source_path"].tolist() == [str(first), str(second)]
    assert "cloud_thickness_proxy" in frame.columns
    assert not output.with_suffix(".csv.partial").exists()
    assert metadata["feature_version"] == "physical_sun_flow_v2"
    assert metadata["rows"] == 2


def test_stream_physical_image_features_reuses_the_decoded_frame_for_flow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    paths = [
        tmp_path / "2026-05-10_11-20-00.jpg",
        tmp_path / "2026-05-10_11-21-00.jpg",
        tmp_path / "2026-05-10_11-22-00.jpg",
    ]
    for color, path in zip([(100, 140, 220), (120, 150, 215), (110, 130, 205)], paths):
        Image.new("RGB", (48, 48), color=color).save(path)
    index = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2026-05-10 11:20:00", "2026-05-10 11:21:00", "2026-05-10 11:22:00"]),
            "source_path": [str(path) for path in paths],
        }
    )
    cfg = _image_config(tmp_path)
    solar = image_physics._solar_positions(index["timestamp"], cfg)
    base_tasks = [
        (str(row.timestamp), row.source_path, float(row.solar_azimuth), float(row.solar_elevation), cfg["image"])
        for row in index.merge(solar, on="timestamp", how="left").itertuples(index=False)
    ]
    expected = pd.DataFrame([image_physics._base_feature_task(task) for task in base_tasks]).sort_values("timestamp").reset_index(drop=True)
    previous_path = None
    flow_rows = []
    for row in expected.itertuples(index=False):
        flow_rows.append(image_physics._flow_task((previous_path, str(row.source_path), float(row.sun_x), float(row.sun_y), cfg["image"])))
        previous_path = str(row.source_path)
    expected = pd.concat([expected, pd.DataFrame(flow_rows)], axis=1)
    expected_path = tmp_path / "expected_features.csv"
    expected.to_csv(expected_path, index=False)
    expected = pd.read_csv(expected_path)
    expected["timestamp"] = pd.to_datetime(expected["timestamp"])

    read_count = 0
    original_read = image_physics._read_unwrapped

    def count_reads(*args, **kwargs):
        nonlocal read_count
        read_count += 1
        return original_read(*args, **kwargs)

    monkeypatch.setattr(image_physics, "_read_unwrapped", count_reads)
    output = tmp_path / "image_features.csv"
    stream_physical_image_features(cfg, image_index=index, output_path=output, batch_size=2)

    actual = pd.read_csv(output)
    actual["timestamp"] = pd.to_datetime(actual["timestamp"])
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False, check_exact=True)
    assert read_count == len(index)


def test_stream_physical_image_features_preserves_completed_cache_on_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    source = tmp_path / "2026-05-10_11-20-00.jpg"
    Image.new("RGB", (48, 48), color=(100, 140, 220)).save(source)
    index = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2026-05-10 11:20:00"]),
            "source_path": [str(source)],
        }
    )
    output = tmp_path / "image_features.csv"
    output.write_text("completed-cache\n", encoding="utf-8")

    def fail_feature_task(_task):
        raise RuntimeError("image decode failed")

    monkeypatch.setattr(image_physics, "_base_feature_with_flow_state_task", fail_feature_task)

    with pytest.raises(RuntimeError, match="image decode failed"):
        stream_physical_image_features(
            _image_config(tmp_path),
            image_index=index,
            output_path=output,
            batch_size=1,
        )

    assert output.read_text(encoding="utf-8") == "completed-cache\n"


def test_stream_physical_image_features_restores_the_completed_cache_when_csv_publish_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    source = tmp_path / "2026-05-10_11-20-00.jpg"
    Image.new("RGB", (48, 48), color=(100, 140, 220)).save(source)
    index = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2026-05-10 11:20:00"]),
            "source_path": [str(source)],
        }
    )
    output = tmp_path / "image_features.csv"
    initial_cfg = _image_config(tmp_path)
    stream_physical_image_features(initial_cfg, image_index=index, output_path=output, batch_size=1)
    old_csv = output.read_bytes()
    metadata_path = output.with_suffix(".meta.json")
    old_metadata = metadata_path.read_bytes()
    next_cfg = deepcopy(initial_cfg)
    next_cfg["image"]["sun_roi_radius_px"] = 3
    partial = output.with_suffix(".csv.partial")
    original_replace = Path.replace

    def fail_csv_publish(path: Path, target: str | Path):
        if path == partial and Path(target) == output:
            raise OSError("csv publish failed")
        return original_replace(path, target)

    monkeypatch.setattr(Path, "replace", fail_csv_publish)

    with pytest.raises(OSError, match="csv publish failed"):
        stream_physical_image_features(next_cfg, image_index=index, output_path=output, batch_size=1)

    assert output.read_bytes() == old_csv
    assert metadata_path.read_bytes() == old_metadata
    image_physics.validate_image_feature_cache(output, index, initial_cfg)


def test_stream_physical_image_features_restores_the_completed_cache_when_metadata_publish_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    source = tmp_path / "2026-05-10_11-20-00.jpg"
    Image.new("RGB", (48, 48), color=(100, 140, 220)).save(source)
    index = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2026-05-10 11:20:00"]),
            "source_path": [str(source)],
        }
    )
    output = tmp_path / "image_features.csv"
    initial_cfg = _image_config(tmp_path)
    stream_physical_image_features(initial_cfg, image_index=index, output_path=output, batch_size=1)
    old_csv = output.read_bytes()
    metadata_path = output.with_suffix(".meta.json")
    old_metadata = metadata_path.read_bytes()
    next_cfg = deepcopy(initial_cfg)
    next_cfg["image"]["sun_roi_radius_px"] = 3
    metadata_partial = metadata_path.with_suffix(f"{metadata_path.suffix}.partial")
    original_replace = Path.replace

    def fail_metadata_publish(path: Path, target: str | Path):
        if path == metadata_partial and Path(target) == metadata_path:
            raise OSError("metadata publish failed")
        return original_replace(path, target)

    monkeypatch.setattr(Path, "replace", fail_metadata_publish)

    with pytest.raises(OSError, match="metadata publish failed"):
        stream_physical_image_features(next_cfg, image_index=index, output_path=output, batch_size=1)

    assert output.read_bytes() == old_csv
    assert metadata_path.read_bytes() == old_metadata
    image_physics.validate_image_feature_cache(output, index, initial_cfg)


def test_publish_image_feature_cache_restores_all_artifacts_when_index_publish_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    output = tmp_path / "image_features.csv"
    metadata_path = output.with_suffix(".meta.json")
    index_path = tmp_path / "image_index.csv"
    partial = output.with_suffix(".csv.partial")
    metadata_partial = metadata_path.with_suffix(f"{metadata_path.suffix}.partial")
    index_partial = index_path.with_suffix(".csv.partial")
    output.write_text("old-features\n", encoding="utf-8")
    metadata_path.write_text("old-metadata\n", encoding="utf-8")
    index_path.write_text("old-index\n", encoding="utf-8")
    partial.write_text("new-features\n", encoding="utf-8")
    metadata_partial.write_text("new-metadata\n", encoding="utf-8")
    index_partial.write_text("new-index\n", encoding="utf-8")
    original_replace = Path.replace

    def fail_index_publish(path: Path, target: str | Path):
        if path == index_partial and Path(target) == index_path:
            raise OSError("index publish failed")
        return original_replace(path, target)

    monkeypatch.setattr(Path, "replace", fail_index_publish)

    with pytest.raises(OSError, match="index publish failed"):
        image_physics._publish_image_feature_cache(
            output,
            partial,
            metadata_path,
            metadata_partial,
            index_path=index_path,
            index_partial=index_partial,
        )

    assert output.read_text(encoding="utf-8") == "old-features\n"
    assert metadata_path.read_text(encoding="utf-8") == "old-metadata\n"
    assert index_path.read_text(encoding="utf-8") == "old-index\n"


def test_stream_physical_image_features_rejects_a_skipped_indexed_image(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    first = tmp_path / "2026-05-10_11-20-00.jpg"
    skipped = tmp_path / "2026-05-10_11-21-00.jpg"
    Image.new("RGB", (48, 48), color=(100, 140, 220)).save(first)
    Image.new("RGB", (48, 48), color=(120, 150, 215)).save(skipped)
    index = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2026-05-10 11:20:00", "2026-05-10 11:21:00"]),
            "source_path": [str(first), str(skipped)],
        }
    )
    output = tmp_path / "image_features.csv"
    output.write_text("completed-cache\n", encoding="utf-8")
    original = image_physics._base_feature_with_flow_state_task

    def skip_one_feature(task):
        if task[1] == str(skipped):
            return None
        return original(task)

    monkeypatch.setattr(image_physics, "_base_feature_with_flow_state_task", skip_one_feature)

    with pytest.raises(RuntimeError, match="Failed to extract physical features for 1 indexed image"):
        stream_physical_image_features(
            _image_config(tmp_path),
            image_index=index,
            output_path=output,
            batch_size=2,
        )

    assert output.read_text(encoding="utf-8") == "completed-cache\n"


def test_stream_physical_image_features_rejects_a_concurrent_writer(tmp_path: Path):
    source = tmp_path / "2026-05-10_11-20-00.jpg"
    Image.new("RGB", (48, 48), color=(100, 140, 220)).save(source)
    index = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2026-05-10 11:20:00"]),
            "source_path": [str(source)],
        }
    )
    output = tmp_path / "image_features.csv"
    lock_path = output.with_suffix(".csv.lock")

    with lock_path.open("w", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="already running"):
            stream_physical_image_features(
                _image_config(tmp_path),
                image_index=index,
                output_path=output,
            )
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def test_stream_physical_image_features_rejects_a_row_with_the_wrong_index_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    source = tmp_path / "2026-05-10_11-20-00.jpg"
    Image.new("RGB", (48, 48), color=(100, 140, 220)).save(source)
    index = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2026-05-10 11:20:00"]),
            "source_path": [str(source)],
        }
    )
    output = tmp_path / "image_features.csv"
    original = image_physics._base_feature_with_flow_state_task

    def return_wrong_timestamp(task):
        result = original(task)
        assert result is not None
        row, gray, valid = result
        row["timestamp"] = pd.Timestamp(row["timestamp"]) + pd.Timedelta(minutes=1)
        return row, gray, valid

    monkeypatch.setattr(image_physics, "_base_feature_with_flow_state_task", return_wrong_timestamp)

    with pytest.raises(RuntimeError, match="does not match the image index"):
        stream_physical_image_features(
            _image_config(tmp_path),
            image_index=index,
            output_path=output,
        )
