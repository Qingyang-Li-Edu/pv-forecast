from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from solar_power_forecast.configs import DatasetBuildConfig


ROOT = Path(__file__).resolve().parents[2]
LONG_HORIZON_CONFIGS = (
    "hangyan_day_ahead.yaml",
    "hangyan_short_term.yaml",
    "hangyan_medium_term.yaml",
    "stanford_day_ahead.yaml",
    "stanford_short_term.yaml",
    "stanford_medium_term.yaml",
)
HANGYAN_CONFIGS = (
    "hangyan_single_point.yaml",
    "hangyan_ultra_short.yaml",
    "hangyan_day_ahead.yaml",
    "hangyan_short_term.yaml",
    "hangyan_medium_term.yaml",
)
SITES = ("hangyan", "stanford")
SCALES = ("single_point", "ultra_short", "day_ahead", "short_term", "medium_term")
LONG_SCALES = frozenset({"day_ahead", "short_term", "medium_term"})


def test_disabled_image_config_does_not_require_raw_data_root(tmp_path: Path, monkeypatch):
    config_path = tmp_path / "dataset.yaml"
    config_path.write_text(
        """
project:
  name: test
  scale: single_point
paths:
  pv_path: /tmp/pv.csv
  image_feature_path: /tmp/image.csv
site:
  latitude: 30.0
  longitude: 120.0
time:
  pv_frequency: 1min
split: {}
clear_sky: {}
image:
  enabled: false
  source_dir: ${raw_data_root}/images
""".strip(),
        encoding="utf-8",
    )
    monkeypatch.delenv("RAW_DATA_ROOT", raising=False)

    config = DatasetBuildConfig.from_yaml(config_path)

    assert config.raw["image"]["enabled"] is False


def test_enabled_image_config_does_not_require_raw_data_root_for_dataset_build(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("RAW_DATA_ROOT", raising=False)

    config = DatasetBuildConfig.from_yaml(ROOT / "configs" / "dataset_build" / "hangyan_single_point.yaml")

    assert config.raw["image"]["enabled"] is True


@pytest.mark.parametrize("filename", LONG_HORIZON_CONFIGS)
def test_long_horizon_config_uses_a_validation_strategy(filename: str):
    config = DatasetBuildConfig.from_yaml(ROOT / "configs" / "dataset_build" / filename)

    assert config.raw["split"]["validation_strategy"] == {"type": "last_n_days", "n_days": 20}
    assert config.raw["time"]["pv_frequency"] == "1min"


@pytest.mark.parametrize("filename", HANGYAN_CONFIGS)
def test_hangyan_config_allows_pandas_timestamp_inference(filename: str, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("RAW_DATA_ROOT", "/tmp/solar-forecast-raw")

    config = DatasetBuildConfig.from_yaml(ROOT / "configs" / "dataset_build" / filename)

    assert config.raw["time"]["pv_timestamp_format"] is None


@pytest.mark.parametrize(("site", "scale"), [(site, scale) for site in SITES for scale in SCALES])
def test_dataset_build_configs_use_stage_data_layout(
    site: str,
    scale: str,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("RAW_DATA_ROOT", "/tmp/solar-forecast-raw")
    monkeypatch.delenv("SOLAR_DATA_ROOT", raising=False)

    config = DatasetBuildConfig.from_yaml(ROOT / "configs" / "dataset_build" / f"{site}_{scale}.yaml")
    paths = config.raw["paths"]
    site_root = ROOT / "data" / site

    assert Path(paths["source_dir"]) == site_root / "source"
    assert Path(paths["cloud_dir"]) == site_root / "cloud"
    assert Path(paths["dataset_dir"]) == site_root / "dataset"
    assert {"raw_dir", "processed_dir", "feature_dir"}.isdisjoint(paths)
    expected_pv = "pv_linear.csv" if site == "hangyan" else "pv.csv"
    assert Path(paths["pv_path"]) == site_root / "source" / expected_pv
    assert Path(paths["weather_label_path"]) == site_root / "source" / "weather_labels.csv"
    assert Path(paths["weather_source_path"]) == site_root / "source" / "weather_obs.csv"
    assert Path(paths["dataset_path"]) == site_root / "dataset" / f"{scale}.csv"

    if scale in LONG_SCALES:
        assert Path(paths["weather_extended_path"]) == site_root / "source" / "weather_obs.csv"
        assert Path(paths["weather_nwp_path"]) == site_root / "source" / "weather_nwp.csv"
    else:
        assert Path(paths["image_feature_path"]) == site_root / "cloud" / "features.csv"
        assert Path(paths["image_index_path"]) == site_root / "cloud" / "index.csv"


@pytest.mark.parametrize(("site", "scale"), [(site, scale) for site in SITES for scale in SCALES])
def test_training_configs_use_migrated_dataset_path(site: str, scale: str):
    config = yaml.safe_load((ROOT / "configs" / f"{site}_{scale}.yaml").read_text(encoding="utf-8"))

    assert config["data"]["path"] == f"${{data_root}}/{site}/dataset/{scale}.csv"


@pytest.mark.parametrize("site", SITES)
def test_ingest_configs_write_to_source_stage(site: str):
    config = yaml.safe_load((ROOT / "configs" / "ingest" / f"{site}.yaml").read_text(encoding="utf-8"))

    assert config["output"] == {
        "pv": f"{site}/source/pv.csv",
        "weather": f"{site}/source/weather_obs.csv",
        "weather_labels": f"{site}/source/weather_labels.csv",
        "summary_dir": "outputs/",
    }
