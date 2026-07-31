from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from solar_power_forecast.configs.dataset_config import DatasetBuildConfig
from solar_power_forecast.data.sky_image_features import (
    _cloud_mask,
    _cloud_thickness_proxy,
    _read_unwrapped,
    image_feature_cache_read_lock,
    validate_image_feature_cache,
)


ROOT = Path(__file__).resolve().parents[2]
IMAGE_CACHE_CASES = (
    "hangyan",
    "stanford",
)


def _candidate_data_root() -> Path:
    solar_data_root = os.getenv("SOLAR_DATA_ROOT")
    if not solar_data_root:
        pytest.fail("SOLAR_DATA_ROOT is required when RUN_EXTERNAL_DATA_TESTS=1")

    candidate_root = Path(solar_data_root).expanduser().resolve()
    formal_data_root = (ROOT / "data").resolve()
    if candidate_root.is_relative_to(formal_data_root) or formal_data_root.is_relative_to(candidate_root):
        pytest.fail("SOLAR_DATA_ROOT must not overlap the formal data root")
    return candidate_root


@pytest.mark.parametrize("candidate_root", (ROOT / "data" / "m0-candidate", ROOT))
def test_candidate_data_root_rejects_formal_data_overlap(
    monkeypatch: pytest.MonkeyPatch, candidate_root: Path
):
    monkeypatch.setenv("SOLAR_DATA_ROOT", str(candidate_root))

    with pytest.raises(pytest.fail.Exception, match="must not overlap"):
        _candidate_data_root()


@pytest.mark.external_data
@pytest.mark.skipif(
    os.getenv("RUN_EXTERNAL_DATA_TESTS") != "1",
    reason="set RUN_EXTERNAL_DATA_TESTS=1 after publishing the site image caches",
)
@pytest.mark.parametrize("site", IMAGE_CACHE_CASES)
def test_image_cache_is_complete_causal_and_physical(site: str):
    if not os.getenv("RAW_DATA_ROOT"):
        pytest.fail("RAW_DATA_ROOT is required when RUN_EXTERNAL_DATA_TESTS=1")
    candidate_data_root = _candidate_data_root()

    cfg = DatasetBuildConfig.from_yaml(ROOT / f"configs/dataset_build/{site}_single_point.yaml").raw
    image_cfg = cfg["image"]
    index_path = Path(cfg["paths"]["image_index_path"])
    feature_path = Path(cfg["paths"]["image_feature_path"])
    metadata_path = feature_path.with_suffix(".meta.json")
    source_dir = Path(image_cfg["source_dir"]).resolve()

    assert index_path.resolve().is_relative_to(candidate_data_root)
    assert feature_path.resolve().is_relative_to(candidate_data_root)

    with image_feature_cache_read_lock(feature_path):
        assert index_path.exists(), f"missing published image index: {index_path}"
        assert feature_path.exists(), f"missing published image feature cache: {feature_path}"
        assert metadata_path.exists(), f"missing image cache metadata: {metadata_path}"
        assert not index_path.with_suffix(f"{index_path.suffix}.partial").exists()
        assert not feature_path.with_suffix(f"{feature_path.suffix}.partial").exists()

        image_index = pd.read_csv(index_path)
        features = pd.read_csv(feature_path)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        validate_image_feature_cache(feature_path, image_index, cfg)

    required_index = {"timestamp", "source_timestamp", "source_path", "source_kind", "duplicate_count"}
    required_features = {
        "timestamp",
        "source_path",
        "cloud_coverage_proxy",
        "cloud_thickness_proxy",
        "sun_region_cloud_ratio_physical",
        "sun_region_valid",
        "sun_x",
        "sun_y",
        "fisheye_cx",
        "fisheye_cy",
        "fisheye_radius",
        "cloud_flow_dx_mean",
        "cloud_flow_dy_mean",
        "cloud_flow_speed_mean",
        "cloud_flow_toward_sun",
        "cloud_flow_valid",
    }
    assert required_index.issubset(image_index.columns)
    assert required_features.issubset(features.columns)
    assert len(image_index) == len(features)
    assert metadata["rows"] == len(image_index)

    image_index["timestamp"] = pd.to_datetime(image_index["timestamp"], format="mixed")
    image_index["source_timestamp"] = pd.to_datetime(image_index["source_timestamp"], format="mixed")
    features["timestamp"] = pd.to_datetime(features["timestamp"], format="mixed")
    assert image_index["timestamp"].is_monotonic_increasing
    assert not image_index["timestamp"].duplicated().any()
    assert (image_index["source_timestamp"] <= image_index["timestamp"]).all()
    pd.testing.assert_series_equal(
        image_index["timestamp"].reset_index(drop=True),
        image_index["source_timestamp"].dt.ceil(image_cfg["sample_frequency"]).reset_index(drop=True),
        check_names=False,
    )
    pd.testing.assert_frame_equal(
        features[["timestamp", "source_path"]].reset_index(drop=True),
        image_index[["timestamp", "source_path"]].reset_index(drop=True),
        check_dtype=False,
    )

    paths = [Path(value) for value in image_index["source_path"]]
    missing_paths = [path for path in paths if not path.is_file()]
    outside_source_dir = [path for path in paths if not path.resolve().is_relative_to(source_dir)]
    assert not missing_paths, f"{len(missing_paths)} indexed source image(s) are missing"
    assert not outside_source_dir, f"{len(outside_source_dir)} indexed source image(s) are outside {source_dir}"

    base_columns = ["cloud_coverage_proxy", "cloud_thickness_proxy", "sun_region_cloud_ratio_physical"]
    assert np.isfinite(features[base_columns].to_numpy(dtype=float)).all()
    assert ((features[base_columns] >= 0.0) & (features[base_columns] <= 1.0)).all().all()
    flow_columns = [
        "cloud_flow_dx_mean",
        "cloud_flow_dy_mean",
        "cloud_flow_speed_mean",
        "cloud_flow_toward_sun",
    ]
    assert np.isfinite(features[flow_columns].to_numpy(dtype=float)).all()
    assert set(features["cloud_flow_valid"].dropna().astype(int).unique()).issubset({0, 1})

    sample_rows = features.iloc[np.linspace(0, len(features) - 1, 9, dtype=int)]
    for row in sample_rows.itertuples(index=False):
        unwrapped, _circle = _read_unwrapped(Path(row.source_path), image_cfg)
        cloud_mask, _gray, _valid = _cloud_mask(unwrapped)
        expected_thickness = _cloud_thickness_proxy(unwrapped, cloud_mask)
        np.testing.assert_allclose(row.cloud_thickness_proxy, expected_thickness, rtol=0.0, atol=1e-12)
