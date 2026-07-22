from __future__ import annotations

from pathlib import Path

from solar_power_forecast.data import build_day_ahead_dataset
from solar_power_forecast.data.day_ahead_builder import DAY_AHEAD_FEATURES, OPTIONAL_FEATURES

from tests.data.builder_helpers import (
    N_DAYS,
    base_site_and_time_cfg,
    write_synthetic_pv_csv,
    write_synthetic_weather_csv,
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


def test_build_day_ahead_dataset_produces_required_schema(tmp_path: Path):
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
    import pandas as pd

    frame = pd.read_csv(dataset_path, parse_dates=["issue_date", "issue_time", "target_time"])
    assert not frame.empty
    assert REQUIRED_COLUMNS.issubset(frame.columns)
    for feature in DAY_AHEAD_FEATURES + OPTIONAL_FEATURES:
        assert feature in frame.columns, f"missing feature column: {feature}"
    assert set(frame["split"].unique()).issubset({"train", "test"})
    assert (frame["horizon_min"].isin([15, 30, 60])).all()
    assert frame["issue_date"].dt.normalize().nunique() <= N_DAYS
