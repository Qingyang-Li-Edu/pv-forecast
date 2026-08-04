from __future__ import annotations

import json
from pathlib import Path
import threading

import pandas as pd
import pytest

import solar_power_forecast.data.sky_image_features as image_physics
from solar_power_forecast.data.sky_image_features import (
    build_timestamped_image_index,
    image_feature_checksum,
    image_feature_config_fingerprint,
    image_index_fingerprint,
)
import solar_power_forecast.data.short_horizon_dataset as ultra_short_builder
from solar_power_forecast.data.short_horizon_dataset import _attach_cloud_features


def _write_current_feature_metadata(feature_path: Path, index_path: Path, rows: int) -> None:
    feature_path.with_suffix(".meta.json").write_text(
        json.dumps(
            {
                "feature_version": "physical_sun_flow_v2",
                "timestamp_contract": "capture_time_ceil_to_sample_frequency; issue_time_backward_match",
                "rows": rows,
                "index_fingerprint": image_index_fingerprint(pd.read_csv(index_path)),
                "image_config_fingerprint": image_feature_config_fingerprint({"sample_frequency": "1min"}),
                "feature_sha256": image_feature_checksum(feature_path),
            }
        ),
        encoding="utf-8",
    )


def test_device_capture_is_available_at_the_next_full_minute(tmp_path: Path):
    image_root = tmp_path / "images"
    image_root.mkdir()
    device_image = image_root / "10.11.1.41_01_20260510112106364_TIMING.jpg"
    device_image.write_bytes(b"image")

    index = build_timestamped_image_index(image_root, sample_frequency="1min")

    assert index.loc[0, "source_timestamp"] == pd.Timestamp("2026-05-10 11:21:06.364")
    assert index.loc[0, "timestamp"] == pd.Timestamp("2026-05-10 11:22:00")


def test_image_index_recurses_deduplicates_and_prefers_root_canonical_image(tmp_path: Path):
    image_root = tmp_path / "images"
    nested = image_root / "imported"
    nested.mkdir(parents=True)
    canonical = image_root / "2026-05-10_11-21-00.jpg"
    nested_canonical = nested / "2026-05-10_11-21-00.jpg"
    nested_device = nested / "10.11.1.41_01_20260510112100000_TIMING.jpg"
    macos_sidecar = image_root / "._2026-05-10_11-21-00.jpg"
    for image_path in (canonical, nested_canonical, nested_device, macos_sidecar):
        image_path.write_bytes(b"image")

    index = build_timestamped_image_index(image_root, sample_frequency="1min")

    assert len(index) == 1
    assert index.loc[0, "timestamp"] == pd.Timestamp("2026-05-10 11:21:00")
    assert index.loc[0, "source_timestamp"] == pd.Timestamp("2026-05-10 11:21:00")
    assert index.loc[0, "source_path"] == str(canonical)
    assert index.loc[0, "source_kind"] == "canonical"
    assert index.loc[0, "duplicate_count"] == 2


def test_image_index_fingerprint_accepts_mixed_csv_timestamp_precision():
    mixed_precision_index = pd.DataFrame(
        {
            "timestamp": ["2026-05-10 11:20:00", "2026-05-10 11:21:00.000"],
            "source_timestamp": ["2026-05-10 11:20:00", "2026-05-10 11:20:06.364"],
            "source_path": ["/images/first.jpg", "/images/second.jpg"],
        }
    )
    canonical_index = mixed_precision_index.copy()
    canonical_index["timestamp"] = pd.to_datetime(canonical_index["timestamp"], format="mixed")
    canonical_index["source_timestamp"] = pd.to_datetime(canonical_index["source_timestamp"], format="mixed")

    assert image_index_fingerprint(mixed_precision_index) == image_index_fingerprint(canonical_index)


def test_cloud_attachment_accepts_mixed_csv_timestamp_precision(tmp_path: Path):
    first_image = tmp_path / "first.jpg"
    second_image = tmp_path / "second.jpg"
    first_image.write_bytes(b"first")
    second_image.write_bytes(b"second")
    index_path = tmp_path / "image_index.csv"
    feature_path = tmp_path / "image_features.csv"
    pd.DataFrame(
        {
            "timestamp": ["2026-05-10 11:20:00", "2026-05-10 11:21:00.000"],
            "source_timestamp": ["2026-05-10 11:20:00", "2026-05-10 11:20:06.364"],
            "source_path": [str(first_image), str(second_image)],
        }
    ).to_csv(index_path, index=False)
    pd.DataFrame(
        {
            "timestamp": ["2026-05-10 11:20:00", "2026-05-10 11:21:00"],
            "source_path": [str(first_image), str(second_image)],
            "cloud_coverage_proxy": [0.2, 0.3],
        }
    ).to_csv(feature_path, index=False)
    _write_current_feature_metadata(feature_path, index_path, rows=2)
    samples = pd.DataFrame(
        {
            "timestamp": [pd.Timestamp("2026-05-10 11:20:00")],
            "issue_time": [pd.Timestamp("2026-05-10 11:20:00")],
            "target_time": [pd.Timestamp("2026-05-10 11:21:00")],
            "horizon_step": [1],
        }
    )
    cfg = {
        "paths": {"image_index_path": str(index_path), "image_feature_path": str(feature_path)},
        "image": {
            "source_dir": str(tmp_path),
            "sample_frequency": "1min",
            "merge_tolerance_minutes": 2,
            "base_columns": ["cloud_coverage_proxy"],
            "dynamic": {"diff_minutes": [], "slope_minutes": 1},
        },
    }

    result = _attach_cloud_features(samples, cfg)

    assert result.loc[0, "cloud_coverage_proxy"] == 0.2


def test_cloud_attachment_rejects_feature_cache_without_current_metadata(tmp_path: Path):
    image_path = tmp_path / "image.jpg"
    image_path.write_bytes(b"image")
    index_path = tmp_path / "image_index.csv"
    feature_path = tmp_path / "image_features.csv"
    pd.DataFrame(
        {
            "timestamp": ["2026-05-10 11:20:00"],
            "source_timestamp": ["2026-05-10 11:20:00"],
            "source_path": [str(image_path)],
        }
    ).to_csv(index_path, index=False)
    pd.DataFrame(
        {
            "timestamp": ["2026-05-10 11:20:00"],
            "source_path": [str(image_path)],
            "cloud_coverage_proxy": [0.2],
            "sun_region_valid": [1],
            "cloud_flow_dx_mean": [0.0],
            "cloud_flow_dy_mean": [0.0],
            "cloud_flow_speed_mean": [0.0],
            "cloud_flow_toward_sun": [0.0],
            "cloud_flow_valid": [1],
        }
    ).to_csv(feature_path, index=False)
    samples = pd.DataFrame(
        {
            "timestamp": [pd.Timestamp("2026-05-10 11:20:00")],
            "issue_time": [pd.Timestamp("2026-05-10 11:20:00")],
            "target_time": [pd.Timestamp("2026-05-10 11:21:00")],
            "horizon_step": [1],
        }
    )
    cfg = {
        "paths": {"image_index_path": str(index_path), "image_feature_path": str(feature_path)},
        "image": {
            "source_dir": str(tmp_path),
            "sample_frequency": "1min",
            "merge_tolerance_minutes": 2,
            "base_columns": ["cloud_coverage_proxy"],
            "dynamic": {"diff_minutes": [], "slope_minutes": 1},
        },
    }

    with pytest.raises(RuntimeError, match="missing current extraction metadata"):
        _attach_cloud_features(samples, cfg)


def test_cloud_attachment_rejects_an_index_without_source_capture_time(tmp_path: Path):
    image_path = tmp_path / "image.jpg"
    image_path.write_bytes(b"image")
    index_path = tmp_path / "image_index.csv"
    feature_path = tmp_path / "image_features.csv"
    pd.DataFrame(
        {
            "timestamp": ["2026-05-10 11:20:00"],
            "source_path": [str(image_path)],
        }
    ).to_csv(index_path, index=False)
    pd.DataFrame(
        {
            "timestamp": ["2026-05-10 11:20:00"],
            "source_path": [str(image_path)],
            "cloud_coverage_proxy": [0.2],
            "sun_region_valid": [1],
            "cloud_flow_dx_mean": [0.0],
            "cloud_flow_dy_mean": [0.0],
            "cloud_flow_speed_mean": [0.0],
            "cloud_flow_toward_sun": [0.0],
            "cloud_flow_valid": [1],
        }
    ).to_csv(feature_path, index=False)
    _write_current_feature_metadata(feature_path, index_path, rows=1)
    samples = pd.DataFrame(
        {
            "timestamp": [pd.Timestamp("2026-05-10 11:20:00")],
            "issue_time": [pd.Timestamp("2026-05-10 11:20:00")],
            "target_time": [pd.Timestamp("2026-05-10 11:21:00")],
            "horizon_step": [1],
        }
    )
    cfg = {
        "paths": {"image_index_path": str(index_path), "image_feature_path": str(feature_path)},
        "image": {
            "source_dir": str(tmp_path),
            "sample_frequency": "1min",
            "merge_tolerance_minutes": 2,
            "base_columns": ["cloud_coverage_proxy"],
            "dynamic": {"diff_minutes": [], "slope_minutes": 1},
        },
    }

    with pytest.raises(RuntimeError, match="does not preserve source capture timestamps"):
        _attach_cloud_features(samples, cfg)


def test_cloud_attachment_rejects_feature_cache_with_a_stale_content_checksum(tmp_path: Path):
    image_path = tmp_path / "image.jpg"
    image_path.write_bytes(b"image")
    index_path = tmp_path / "image_index.csv"
    feature_path = tmp_path / "image_features.csv"
    pd.DataFrame(
        {
            "timestamp": ["2026-05-10 11:20:00"],
            "source_timestamp": ["2026-05-10 11:20:00"],
            "source_path": [str(image_path)],
        }
    ).to_csv(index_path, index=False)
    pd.DataFrame(
        {
            "timestamp": ["2026-05-10 11:20:00"],
            "source_path": [str(image_path)],
            "cloud_coverage_proxy": [0.2],
            "sun_region_valid": [1],
            "cloud_flow_dx_mean": [0.0],
            "cloud_flow_dy_mean": [0.0],
            "cloud_flow_speed_mean": [0.0],
            "cloud_flow_toward_sun": [0.0],
            "cloud_flow_valid": [1],
        }
    ).to_csv(feature_path, index=False)
    _write_current_feature_metadata(feature_path, index_path, rows=1)
    meta_path = feature_path.with_suffix(".meta.json")
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    metadata["feature_sha256"] = "stale"
    meta_path.write_text(json.dumps(metadata), encoding="utf-8")
    samples = pd.DataFrame(
        {
            "timestamp": [pd.Timestamp("2026-05-10 11:20:00")],
            "issue_time": [pd.Timestamp("2026-05-10 11:20:00")],
            "target_time": [pd.Timestamp("2026-05-10 11:21:00")],
            "horizon_step": [1],
        }
    )
    cfg = {
        "paths": {"image_index_path": str(index_path), "image_feature_path": str(feature_path)},
        "image": {
            "source_dir": str(tmp_path),
            "sample_frequency": "1min",
            "merge_tolerance_minutes": 2,
            "base_columns": ["cloud_coverage_proxy"],
            "dynamic": {"diff_minutes": [], "slope_minutes": 1},
        },
    }

    with pytest.raises(RuntimeError, match="metadata does not match"):
        _attach_cloud_features(samples, cfg)


def test_cloud_attachment_rejects_feature_cache_from_different_image_parameters(tmp_path: Path):
    image_path = tmp_path / "image.jpg"
    image_path.write_bytes(b"image")
    index_path = tmp_path / "image_index.csv"
    feature_path = tmp_path / "image_features.csv"
    pd.DataFrame(
        {
            "timestamp": ["2026-05-10 11:20:00"],
            "source_timestamp": ["2026-05-10 11:20:00"],
            "source_path": [str(image_path)],
        }
    ).to_csv(index_path, index=False)
    pd.DataFrame(
        {
            "timestamp": ["2026-05-10 11:20:00"],
            "source_path": [str(image_path)],
            "cloud_coverage_proxy": [0.2],
            "sun_region_valid": [1],
            "cloud_flow_dx_mean": [0.0],
            "cloud_flow_dy_mean": [0.0],
            "cloud_flow_speed_mean": [0.0],
            "cloud_flow_toward_sun": [0.0],
            "cloud_flow_valid": [1],
        }
    ).to_csv(feature_path, index=False)
    _write_current_feature_metadata(feature_path, index_path, rows=1)
    meta_path = feature_path.with_suffix(".meta.json")
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    metadata["image_config_fingerprint"] = "stale"
    meta_path.write_text(json.dumps(metadata), encoding="utf-8")
    samples = pd.DataFrame(
        {
            "timestamp": [pd.Timestamp("2026-05-10 11:20:00")],
            "issue_time": [pd.Timestamp("2026-05-10 11:20:00")],
            "target_time": [pd.Timestamp("2026-05-10 11:21:00")],
            "horizon_step": [1],
        }
    )
    cfg = {
        "paths": {"image_index_path": str(index_path), "image_feature_path": str(feature_path)},
        "image": {
            "source_dir": str(tmp_path),
            "sample_frequency": "1min",
            "merge_tolerance_minutes": 2,
            "base_columns": ["cloud_coverage_proxy"],
            "dynamic": {"diff_minutes": [], "slope_minutes": 1},
        },
    }

    with pytest.raises(RuntimeError, match="metadata does not match"):
        _attach_cloud_features(samples, cfg)


def test_cloud_attachment_rejects_feature_cache_from_different_solar_position_inputs(tmp_path: Path):
    image_path = tmp_path / "image.jpg"
    image_path.write_bytes(b"image")
    index_path = tmp_path / "image_index.csv"
    feature_path = tmp_path / "image_features.csv"
    pd.DataFrame(
        {
            "timestamp": ["2026-05-10 11:20:00"],
            "source_timestamp": ["2026-05-10 11:20:00"],
            "source_path": [str(image_path)],
        }
    ).to_csv(index_path, index=False)
    pd.DataFrame(
        {
            "timestamp": ["2026-05-10 11:20:00"],
            "source_path": [str(image_path)],
            "cloud_coverage_proxy": [0.2],
            "sun_region_valid": [1],
            "cloud_flow_dx_mean": [0.0],
            "cloud_flow_dy_mean": [0.0],
            "cloud_flow_speed_mean": [0.0],
            "cloud_flow_toward_sun": [0.0],
            "cloud_flow_valid": [1],
        }
    ).to_csv(feature_path, index=False)
    _write_current_feature_metadata(feature_path, index_path, rows=1)
    samples = pd.DataFrame(
        {
            "timestamp": [pd.Timestamp("2026-05-10 11:20:00")],
            "issue_time": [pd.Timestamp("2026-05-10 11:20:00")],
            "target_time": [pd.Timestamp("2026-05-10 11:21:00")],
            "horizon_step": [1],
        }
    )
    cfg = {
        "project": {"timezone": "Asia/Shanghai"},
        "site": {"latitude": 30.0, "longitude": 120.0, "altitude_m": 10.0},
        "paths": {"image_index_path": str(index_path), "image_feature_path": str(feature_path)},
        "image": {
            "source_dir": str(tmp_path),
            "sample_frequency": "1min",
            "merge_tolerance_minutes": 2,
            "base_columns": ["cloud_coverage_proxy"],
            "dynamic": {"diff_minutes": [], "slope_minutes": 1},
        },
    }

    with pytest.raises(RuntimeError, match="metadata does not match"):
        _attach_cloud_features(samples, cfg)


def test_cloud_attachment_excludes_a_source_captured_after_issue_time(tmp_path: Path):
    index_path = tmp_path / "image_index.csv"
    feature_path = tmp_path / "image_features.csv"
    previous = tmp_path / "previous.jpg"
    stale_future = tmp_path / "stale_future.jpg"
    previous.write_bytes(b"previous")
    stale_future.write_bytes(b"future")

    pd.DataFrame(
        {
            "timestamp": ["2026-05-10 11:20:00", "2026-05-10 11:22:00"],
            "source_timestamp": ["2026-05-10 11:20:00", "2026-05-10 11:21:06"],
            "source_path": [str(previous), str(stale_future)],
            "source_kind": ["canonical", "device"],
            "duplicate_count": [0, 0],
        }
    ).to_csv(index_path, index=False)
    pd.DataFrame(
        {
            "timestamp": ["2026-05-10 11:20:00", "2026-05-10 11:22:00"],
            "source_path": [str(previous), str(stale_future)],
            "cloud_coverage_proxy": [0.2, 0.75],
            "sun_region_valid": [1, 1],
            "cloud_flow_dx_mean": [0.0, 0.0],
            "cloud_flow_dy_mean": [0.0, 0.0],
            "cloud_flow_speed_mean": [0.0, 0.0],
            "cloud_flow_toward_sun": [0.0, 0.0],
            "cloud_flow_valid": [1, 1],
        }
    ).to_csv(feature_path, index=False)
    _write_current_feature_metadata(feature_path, index_path, rows=2)
    samples = pd.DataFrame(
        {
            "timestamp": [pd.Timestamp("2026-05-10 11:21:00"), pd.Timestamp("2026-05-10 11:22:00")],
            "issue_time": [pd.Timestamp("2026-05-10 11:21:00"), pd.Timestamp("2026-05-10 11:22:00")],
            "target_time": [pd.Timestamp("2026-05-10 11:22:00"), pd.Timestamp("2026-05-10 11:23:00")],
            "horizon_step": [1, 1],
        }
    )
    cfg = {
        "paths": {"image_index_path": str(index_path), "image_feature_path": str(feature_path)},
        "image": {
            "source_dir": str(tmp_path),
            "sample_frequency": "1min",
            "merge_tolerance_minutes": 2,
            "base_columns": ["cloud_coverage_proxy"],
            "dynamic": {"diff_minutes": [], "slope_minutes": 1},
        },
    }

    result = _attach_cloud_features(samples, cfg)

    assert result.loc[0, "cloud_coverage_proxy"] == 0.2
    assert result.loc[0, "cloud_coverage_proxy_missing"] == 0
    assert result.loc[1, "cloud_coverage_proxy"] == 0.75


def test_cloud_attachment_rejects_an_incomplete_shared_feature_cache(tmp_path: Path):
    image_path = tmp_path / "image.jpg"
    image_path.write_bytes(b"image")
    index_path = tmp_path / "image_index.csv"
    feature_path = tmp_path / "image_features.csv"
    pd.DataFrame(
        {
            "timestamp": ["2026-05-10 11:20:00"],
            "source_timestamp": ["2026-05-10 11:20:00"],
            "source_path": [str(image_path)],
        }
    ).to_csv(index_path, index=False)
    pd.DataFrame(
        {
            "timestamp": ["2026-05-10 11:20:00"],
            "source_path": [str(image_path)],
            "cloud_coverage_proxy": [0.2],
        }
    ).to_csv(feature_path, index=False)
    _write_current_feature_metadata(feature_path, index_path, rows=1)
    samples = pd.DataFrame(
        {
            "timestamp": [pd.Timestamp("2026-05-10 11:20:00")],
            "issue_time": [pd.Timestamp("2026-05-10 11:20:00")],
            "target_time": [pd.Timestamp("2026-05-10 11:21:00")],
            "horizon_step": [1],
        }
    )
    cfg = {
        "paths": {"image_index_path": str(index_path), "image_feature_path": str(feature_path)},
        "image": {
            "source_dir": str(tmp_path),
            "sample_frequency": "1min",
            "merge_tolerance_minutes": 2,
            "base_columns": ["cloud_coverage_proxy", "cloud_thickness_proxy"],
            "dynamic": {"diff_minutes": [], "slope_minutes": 1},
        },
    }
    with pytest.raises(RuntimeError, match="Incomplete image feature cache"):
        _attach_cloud_features(samples, cfg)


def test_cloud_attachment_rejects_feature_cache_from_a_different_image_source(tmp_path: Path):
    index_path = tmp_path / "image_index.csv"
    feature_path = tmp_path / "image_features.csv"
    expected_image = tmp_path / "expected.jpg"
    stale_image = tmp_path / "stale.jpg"
    pd.DataFrame(
        {
            "timestamp": ["2026-05-10 11:20:00"],
            "source_timestamp": ["2026-05-10 11:20:00"],
            "source_path": [str(expected_image)],
        }
    ).to_csv(index_path, index=False)
    pd.DataFrame(
        {
            "timestamp": ["2026-05-10 11:20:00"],
            "source_path": [str(stale_image)],
            "cloud_coverage_proxy": [0.2],
            "sun_region_valid": [1],
            "cloud_flow_dx_mean": [0.0],
            "cloud_flow_dy_mean": [0.0],
            "cloud_flow_speed_mean": [0.0],
            "cloud_flow_toward_sun": [0.0],
            "cloud_flow_valid": [1],
        }
    ).to_csv(feature_path, index=False)
    _write_current_feature_metadata(feature_path, index_path, rows=1)
    samples = pd.DataFrame(
        {
            "timestamp": [pd.Timestamp("2026-05-10 11:20:00")],
            "issue_time": [pd.Timestamp("2026-05-10 11:20:00")],
            "target_time": [pd.Timestamp("2026-05-10 11:21:00")],
            "horizon_step": [1],
        }
    )
    cfg = {
        "paths": {"image_index_path": str(index_path), "image_feature_path": str(feature_path)},
        "image": {
            "source_dir": str(tmp_path),
            "sample_frequency": "1min",
            "merge_tolerance_minutes": 2,
            "base_columns": ["cloud_coverage_proxy"],
            "dynamic": {"diff_minutes": [], "slope_minutes": 1},
        },
    }

    with pytest.raises(RuntimeError, match="does not match the image index"):
        _attach_cloud_features(samples, cfg)


def test_cloud_attachment_excludes_a_concurrent_cache_writer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    image_path = tmp_path / "image.jpg"
    image_path.write_bytes(b"image")
    index_path = tmp_path / "image_index.csv"
    feature_path = tmp_path / "image_features.csv"
    pd.DataFrame(
        {
            "timestamp": ["2026-05-10 11:20:00"],
            "source_timestamp": ["2026-05-10 11:20:00"],
            "source_path": [str(image_path)],
        }
    ).to_csv(index_path, index=False)
    pd.DataFrame(
        {
            "timestamp": ["2026-05-10 11:20:00"],
            "source_path": [str(image_path)],
            "cloud_coverage_proxy": [0.2],
            "sun_region_valid": [1],
            "cloud_flow_dx_mean": [0.0],
            "cloud_flow_dy_mean": [0.0],
            "cloud_flow_speed_mean": [0.0],
            "cloud_flow_toward_sun": [0.0],
            "cloud_flow_valid": [1],
        }
    ).to_csv(feature_path, index=False)
    _write_current_feature_metadata(feature_path, index_path, rows=1)
    samples = pd.DataFrame(
        {
            "timestamp": [pd.Timestamp("2026-05-10 11:20:00")],
            "issue_time": [pd.Timestamp("2026-05-10 11:20:00")],
            "target_time": [pd.Timestamp("2026-05-10 11:21:00")],
            "horizon_step": [1],
        }
    )
    cfg = {
        "paths": {"image_index_path": str(index_path), "image_feature_path": str(feature_path)},
        "image": {
            "source_dir": str(tmp_path),
            "sample_frequency": "1min",
            "merge_tolerance_minutes": 2,
            "base_columns": ["cloud_coverage_proxy"],
            "dynamic": {"diff_minutes": [], "slope_minutes": 1},
        },
    }
    validation_started = threading.Event()
    writer_attempted = threading.Event()
    writer_acquired = threading.Event()
    writer_rejected = threading.Event()
    original_validate = ultra_short_builder.validate_image_feature_cache

    def hold_validation(*args, **kwargs):
        validation_started.set()
        assert writer_attempted.wait(timeout=1.0)
        assert not writer_acquired.wait(timeout=0.2)
        return original_validate(*args, **kwargs)

    monkeypatch.setattr(ultra_short_builder, "validate_image_feature_cache", hold_validation)

    def writer() -> None:
        assert validation_started.wait(timeout=1.0)
        writer_attempted.set()
        try:
            with image_physics.image_feature_cache_lock(feature_path):
                writer_acquired.set()
        except RuntimeError:
            writer_rejected.set()

    writer_thread = threading.Thread(target=writer)
    writer_thread.start()
    try:
        result = _attach_cloud_features(samples, cfg)
    finally:
        writer_thread.join(timeout=2.0)

    assert not writer_thread.is_alive()
    assert writer_rejected.is_set()
    assert not writer_acquired.is_set()
    assert result.loc[0, "cloud_coverage_proxy"] == 0.2
