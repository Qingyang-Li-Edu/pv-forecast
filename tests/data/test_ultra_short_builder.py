from __future__ import annotations

from pathlib import Path

import pandas as pd

from solar_power_forecast.data import build_ultra_short_dataset

from tests.data.builder_helpers import (
    base_site_and_time_cfg,
    write_synthetic_pv_csv,
    write_synthetic_weather_csv,
    write_synthetic_weather_labels_csv,
)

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


def test_build_ultra_short_dataset_without_image_features(tmp_path: Path):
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
    import json

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["image_features_enabled"] is False
