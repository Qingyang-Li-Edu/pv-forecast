from __future__ import annotations

import importlib
import os
from pathlib import Path

import pandas as pd
import pytest

from solar_power_forecast.configs import PipelineConfig
from solar_power_forecast.models.model_registry import require_supported_model
from solar_power_forecast.pipeline import PVForecastPipeline
from tests.pipeline.pipeline_helpers import SCALES, SITES
from scripts.validate_artifacts import validate_baseline


ROOT = Path(__file__).resolve().parents[1]


def test_release_uses_project_owned_package_shape():
    package_root = ROOT / "src/solar_power_forecast"
    model_files = {path.name for path in package_root.joinpath("models").glob("*.py")}
    assert {
        "__init__.py",
        "base_forecaster.py",
        "lightgbm_forecaster.py",
        "model_registry.py",
    } == model_files
    assert not (ROOT / "src" / "main").exists()
    assert not (ROOT / "src" / "acceptance").exists()
    assert not (ROOT / "configs" / "sites").exists()
    assert not (ROOT / "configs" / "serving").exists()


def test_model_registry_keeps_unsupported_models_out_of_pipeline():
    require_supported_model("lightgbm")
    with pytest.raises(ValueError, match="Unsupported model=lstm"):
        require_supported_model("lstm")


def test_all_pipeline_configs_exist_and_point_to_existing_feature_datasets():
    missing_paths = []
    for site in SITES:
        for scale in SCALES:
            config_path = ROOT / "configs" / f"{site}_{scale}.yaml"
            assert config_path.exists(), config_path
            config = PipelineConfig.from_yaml(config_path)
            assert config.scale.name == scale
            assert config.scale_name == scale
            data_path = Path(config.data.path)
            assert data_path.parts[-3] == site
            assert data_path.parts[-2] == "features"
            if not data_path.exists():
                missing_paths.append(data_path)
            assert config.output.root_dir == "outputs"
            if scale == "short_term":
                assert Path(config.data.path).name == f"{site}_short_term_dataset.csv"
            if scale == "day_ahead":
                assert Path(config.data.path).name == f"{site}_day_ahead_24h_dataset.csv"
    if missing_paths:
        message = "Training datasets unavailable: " + ", ".join(str(path) for path in missing_paths)
        if "SOLAR_DATA_ROOT" in os.environ:
            pytest.fail(message)
        pytest.skip(message + "; set SOLAR_DATA_ROOT to run data-dependent integration tests")


def test_common_window_configs_cover_21_day_test_windows():
    expected_windows = {
        "hangyan": ("2026-04-20", "2026-05-10"),
        "stanford": ("2019-10-05", "2019-10-25"),
    }
    checked = [
        ("hangyan", "single_point"),
        ("stanford", "single_point"),
        ("stanford", "ultra_short"),
    ]
    for site, scale in checked:
        config = PipelineConfig.from_yaml(ROOT / "configs" / f"{site}_{scale}.yaml")
        if not Path(config.data.path).exists():
            if "SOLAR_DATA_ROOT" in os.environ:
                pytest.fail(f"Training dataset unavailable: {config.data.path}")
            pytest.skip("Set SOLAR_DATA_ROOT to run data-dependent integration tests")
        frame = pd.read_csv(config.data.path, usecols=["split", "target_time"])
        target_time = pd.to_datetime(frame.loc[frame["split"] == "test", "target_time"])
        assert target_time.dt.normalize().nunique() == 21
        assert str(target_time.min().date()) == expected_windows[site][0]
        assert str(target_time.max().date()) == expected_windows[site][1]


def test_single_point_chain_uses_latest_per_horizon_1_2_5_15():
    config = PipelineConfig.from_yaml(ROOT / "configs/hangyan_single_point.yaml")
    assert config.model.architecture == "per_horizon"
    assert list(config.scale.horizon_minutes) == [1, 2, 5, 15]
    assert config.scale.issue_frequency_minutes == 1
    assert config.model.params["n_estimators"] == 650


def test_ultra_short_is_multi_horizon_unified_single_model():
    config = PipelineConfig.from_yaml(ROOT / "configs/hangyan_ultra_short.yaml")
    assert config.model.architecture == "multi_horizon_unified"
    assert list(config.scale.horizon_minutes) == list(range(15, 241, 15))
    assert "horizon_min" in config.model.features
    assert config.model.params["n_estimators"] == 700
    assert config.model.params["learning_rate"] == 0.03
    assert config.model.params["num_leaves"] == 47


def test_pipeline_never_auto_builds_missing_feature_dataset(tmp_path):
    config = PipelineConfig.from_yaml(ROOT / "configs/hangyan_ultra_short.yaml")
    broken = PipelineConfig(
        site_name=config.site_name,
        scale_name=config.scale_name,
        data=config.data.__class__(**{**config.data.__dict__, "path": str(tmp_path / "missing.csv")}),
        scale=config.scale,
        model=config.model,
        evaluation=config.evaluation,
        postprocess=config.postprocess,
        output=config.output,
        raw=config.raw,
    )
    with pytest.raises(FileNotFoundError, match="does not auto-build feature datasets"):
        PVForecastPipeline(broken).run()


def test_pipeline_code_is_orchestration_only():
    pipeline_text = (ROOT / "src/solar_power_forecast/pipeline/forecast_pipeline.py").read_text(encoding="utf-8")
    forbidden = (
        "build_day_ahead_dataset",
        "build_medium_term_dataset",
        "build_dataset(",
        "baseline/reports",
        ".pkl",
        "LGBMRegressor",
        "fit_group_model",
        "StandardScaler",
        "joblib",
    )
    for token in forbidden:
        assert token not in pipeline_text


def test_baseline_artifact_structure_is_portable():
    report = validate_baseline(ROOT)
    assert report["ok"], report


def test_package_imports():
    for module in [
        "solar_power_forecast",
        "solar_power_forecast.configs",
        "solar_power_forecast.pipeline",
        "solar_power_forecast.inference",
        "solar_power_forecast.models",
        "solar_power_forecast.features",
        "solar_power_forecast.visualization",
    ]:
        importlib.import_module(module)
