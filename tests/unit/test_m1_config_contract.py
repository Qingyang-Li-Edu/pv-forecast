"""M1 training configuration contract tests."""

from __future__ import annotations

import csv
import inspect
import json
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from solar_power_forecast.configs import ArtifactConfig, PipelineConfig
from solar_power_forecast.configs.training_config import artifact_config_from_dict
from solar_power_forecast.pipeline.training_pipeline import PVForecastPipeline


ROOT = Path(__file__).resolve().parents[2]
RUN_ID = "20260730_retrain_v2"
CONFIG_CASES = (
    ("hangyan", "single_point"),
    ("hangyan", "ultra_short"),
    ("hangyan", "day_ahead"),
    ("hangyan", "short_term"),
    ("hangyan", "medium_term"),
    ("stanford", "single_point"),
    ("stanford", "ultra_short"),
    ("stanford", "day_ahead"),
    ("stanford", "short_term"),
    ("stanford", "medium_term"),
)
LONG_HORIZON_FEATURES = (
    "csi_issue",
    "csi_rollmean_60_at_issue",
    "forecast_horizon_min",
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos",
    "target_solar_elevation",
    "p_clear_target",
    "obs_cloud_cover_issue_hour",
    "obs_shortwave_radiation_issue_hour",
    "obs_temperature_2m_issue_hour",
    "obs_wind_speed_10m_issue_hour",
    "obs_diffuse_radiation_issue_hour",
    "obs_direct_normal_irradiance_issue_hour",
    "obs_relative_humidity_2m_issue_hour",
    "R_cs_daily_yesterday",
    "R_cs_daily_3d_avg_yesterday",
    "R_cs_daily_7d_avg_yesterday",
    "VI_60min_yesterday",
    "daily_energy_kwh_yesterday",
    "weather_soft_0",
    "weather_soft_1",
    "weather_soft_2",
    "nwp_shortwave_radiation",
    "nwp_direct_radiation",
    "nwp_diffuse_radiation",
    "nwp_direct_normal_irradiance",
    "nwp_temperature_2m",
    "nwp_cloud_cover",
    "nwp_cloud_cover_low",
    "nwp_cloud_cover_mid",
    "nwp_cloud_cover_high",
    "nwp_wind_speed_10m",
    "nwp_relative_humidity_2m",
)


def _config_path(site: str, scale: str) -> Path:
    return ROOT / "configs" / f"{site}_{scale}.yaml"


def _load_config(site: str, scale: str, monkeypatch: pytest.MonkeyPatch) -> PipelineConfig:
    monkeypatch.delenv("SOLAR_DATA_ROOT", raising=False)
    return PipelineConfig.from_yaml(_config_path(site, scale))


def _canonical_capacity_kw(site: str) -> float:
    raw = yaml.safe_load((ROOT / "configs" / "site" / f"{site}.yaml").read_text(encoding="utf-8"))
    return float(raw["data"]["capacity_kw"])


@pytest.mark.parametrize("run_id", ["", "   ", None])
def test_artifact_config_requires_nonempty_run_id(run_id: str | None):
    with pytest.raises(ValueError, match="run_id"):
        ArtifactConfig(run_id=run_id)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="run_id"):
        artifact_config_from_dict({})

    artifact = artifact_config_from_dict({"run_id": RUN_ID})

    assert artifact.run_id == RUN_ID


def test_pipeline_config_requires_explicit_output_config():
    parameter = inspect.signature(PipelineConfig).parameters["output"]

    assert parameter.default is inspect.Parameter.empty


def test_all_training_configs_share_candidate_run_id_and_output_path(monkeypatch: pytest.MonkeyPatch):
    for site, scale in CONFIG_CASES:
        config = _load_config(site, scale, monkeypatch)

        assert config.output.run_id == RUN_ID
        assert PVForecastPipeline(config)._output_dir() == (
            Path("outputs") / "candidates" / RUN_ID / "lightgbm" / scale / site
        )


def test_nonempty_candidate_package_is_not_overwritten(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    config = _load_config("hangyan", "day_ahead", monkeypatch)
    config = replace(config, output=replace(config.output, root_dir=str(tmp_path)))
    output_dir = PVForecastPipeline(config)._output_dir()
    output_dir.mkdir(parents=True)
    (output_dir / "existing-artifact.txt").write_text("keep", encoding="utf-8")

    with pytest.raises(FileExistsError, match="will not be overwritten"):
        PVForecastPipeline(config)._prepare_output_dir()


@pytest.mark.parametrize("site", ["hangyan", "stanford"])
def test_single_point_configs_use_minute_frequency(site: str, monkeypatch: pytest.MonkeyPatch):
    assert _load_config(site, "single_point", monkeypatch).scale.freq == "1min"


@pytest.mark.parametrize("site", ["hangyan", "stanford"])
def test_day_ahead_configs_use_both_issue_hours(site: str, monkeypatch: pytest.MonkeyPatch):
    assert _load_config(site, "day_ahead", monkeypatch).data.issue_hours_local == (8, 20)


@pytest.mark.parametrize(
    ("site", "scale"),
    [(site, scale) for site in ("hangyan", "stanford") for scale in ("day_ahead", "short_term", "medium_term")],
)
def test_long_horizon_configs_use_the_spec_feature_sequence(
    site: str,
    scale: str,
    monkeypatch: pytest.MonkeyPatch,
):
    features = _load_config(site, scale, monkeypatch).model.features

    assert features == LONG_HORIZON_FEATURES
    assert len(features) == 35
    assert len(features) == len(set(features))


@pytest.mark.parametrize(("site", "scale"), CONFIG_CASES)
def test_training_configs_match_dataset_artifacts(
    site: str,
    scale: str,
    monkeypatch: pytest.MonkeyPatch,
):
    config = _load_config(site, scale, monkeypatch)
    dataset_path = ROOT / "data" / site / "dataset" / f"{scale}.csv"
    manifest_path = ROOT / "outputs" / "build" / site / scale / "manifest.json"

    assert Path(config.data.path) == dataset_path

    # data/ 托管在 HuggingFace，不随仓库分发。未下载时跳过而非报错，
    # 否则新克隆的仓库直接跑 pytest 会看到一片 FAILED，误以为代码有问题。
    if not dataset_path.is_file():
        pytest.skip(f"缺少数据集 {dataset_path.relative_to(ROOT)}，请先从 HuggingFace 下载，见 README")

    assert manifest_path.is_file()
    assert config.data.capacity_kw == _canonical_capacity_kw(site)

    with dataset_path.open(newline="", encoding="utf-8") as handle:
        header = next(csv.reader(handle))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Dataset manifests do not currently carry capacity_kw; model manifests do.
    assert manifest["columns"] == header
    assert set(config.model.features).issubset(header)
    assert set(config.model.features).issubset(manifest["columns"])
    expected_time_contract = {
        "freq": config.scale.freq,
        "horizons": list(config.scale.horizon_minutes),
        "issue_hours": list(config.data.issue_hours_local),
    }
    missing_time_keys = expected_time_contract.keys() - manifest.keys()
    assert not missing_time_keys, (
        f"{site}/{scale} dataset manifest is missing time contract keys: {sorted(missing_time_keys)}"
    )
    assert all(type(value) is int for value in manifest["horizons"])
    assert all(type(value) is int for value in manifest["issue_hours"])
    assert {key: manifest[key] for key in expected_time_contract} == expected_time_contract

    dataset_build_config = yaml.safe_load(
        (ROOT / "configs" / "build" / f"{site}_{scale}.yaml").read_text(encoding="utf-8")
    )
    assert dataset_build_config["time"]["forecast_frequency"] == config.scale.freq
