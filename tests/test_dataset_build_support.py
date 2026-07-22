from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from scripts import run_demo
from solar_power_forecast import cli
from solar_power_forecast.configs import DatasetBuildConfig
from solar_power_forecast.configs import dataset_build_config as dataset_build_config_module


ROOT = Path(__file__).resolve().parents[1]
BUILD_CONFIG_ROOT = ROOT / "configs" / "dataset_build"
SITES = ("hangyan", "stanford")
SCALES = ("single_point", "ultra_short", "day_ahead", "short_term", "medium_term")


@pytest.mark.parametrize("site", SITES)
@pytest.mark.parametrize("scale", SCALES)
def test_dataset_build_configs_separate_csv_data_from_build_metadata(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    site: str,
    scale: str,
):
    data_root = tmp_path / "data"
    output_root = tmp_path / "outputs"
    unrelated_cwd = tmp_path / "unrelated-cwd"
    unrelated_cwd.mkdir()
    monkeypatch.setenv("SOLAR_DATA_ROOT", str(data_root))
    monkeypatch.setenv("SOLAR_OUTPUT_ROOT", str(output_root))
    monkeypatch.chdir(unrelated_cwd)
    paths = DatasetBuildConfig.from_yaml(
        BUILD_CONFIG_ROOT / f"{site}_{scale}.yaml",
        scale_name=scale,
    ).raw["paths"]

    metadata_keys = {"split_path", "feature_manifest_path"}
    data_paths = {
        key: Path(value)
        for key, value in paths.items()
        if key.endswith("_path") and key not in metadata_keys
    }
    assert data_paths
    for path in data_paths.values():
        assert path.is_absolute()
        assert path.is_relative_to(data_root)
        assert path.suffix == ".csv"

    expected_metadata = {
        "feature_manifest_path": output_root / "dataset_build" / site / scale / "manifest.json",
    }
    if scale in {"single_point", "ultra_short"}:
        expected_metadata["split_path"] = (
            output_root / "dataset_build" / site / scale / "split.json"
        )

    assert metadata_keys.intersection(paths) == expected_metadata.keys()
    for key, expected_path in expected_metadata.items():
        metadata_path = Path(paths[key])
        assert metadata_path.is_absolute()
        assert not metadata_path.is_relative_to(data_root)
        assert metadata_path == expected_path


@pytest.mark.parametrize(
    "scale",
    ["single_point", "ultra_short", "day_ahead", "short_term", "medium_term"],
)
def test_dataset_build_config_supports_all_forecast_scales(scale: str):
    config = DatasetBuildConfig.from_yaml(
        BUILD_CONFIG_ROOT / "hangyan_day_ahead.yaml",
        scale_name=scale,
    )

    assert config.scale_name == scale


@pytest.mark.parametrize(
    ("site", "scale", "issue_frequency_minutes", "horizon_minutes"),
    [
        ("hangyan", "single_point", 1, [1, 2, 5, 15]),
        ("hangyan", "ultra_short", 15, list(range(15, 241, 15))),
        ("stanford", "single_point", 1, [1, 2, 5, 15]),
        ("stanford", "ultra_short", 15, list(range(15, 241, 15))),
    ],
)
def test_short_horizon_build_configs_are_independent(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    site: str,
    scale: str,
    issue_frequency_minutes: int,
    horizon_minutes: list[int],
):
    data_root = tmp_path / "data"
    output_root = tmp_path / "outputs"
    monkeypatch.setenv("SOLAR_DATA_ROOT", str(data_root))
    monkeypatch.setenv("SOLAR_OUTPUT_ROOT", str(output_root))

    config = DatasetBuildConfig.from_yaml(
        BUILD_CONFIG_ROOT / f"{site}_{scale}.yaml",
        scale_name=scale,
    )

    assert config.raw["project"]["name"] == f"{site}_{scale}"
    assert Path(config.raw["paths"]["dataset_path"]).name == f"{site}_common_window_{scale}_dataset.csv"
    assert Path(config.raw["paths"]["split_path"]) == (
        output_root / "dataset_build" / site / scale / "split.json"
    )
    assert Path(config.raw["paths"]["feature_manifest_path"]) == (
        output_root / "dataset_build" / site / scale / "manifest.json"
    )
    assert config.raw["time"]["issue_frequency_minutes"] == issue_frequency_minutes
    assert config.raw["time"]["horizon_minutes"] == horizon_minutes

    assert config.raw["time"]["pv_frequency"] == "1min"
    assert config.raw["image"]["enabled"] is True


@pytest.mark.parametrize("scale", ["single_point", "ultra_short"])
def test_stanford_short_horizon_build_configs_use_common_window_contract(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    scale: str,
):
    monkeypatch.setenv("SOLAR_DATA_ROOT", str(tmp_path))
    config = DatasetBuildConfig.from_yaml(
        BUILD_CONFIG_ROOT / f"stanford_{scale}.yaml",
        scale_name=scale,
    )

    assert config.raw["data"] == {
        "start_date": "2018-01-01",
        "end_date": "2019-10-25",
    }
    assert config.raw["split"]["test_dates"]["contiguous"] == [
        f"2019-10-{day:02d}" for day in range(5, 26)
    ]
    assert config.raw["split"]["use_validation"] is True
    assert config.raw["split"]["validation_strategy"] == {
        "type": "last_n_days",
        "n_days": 20,
    }


@pytest.mark.parametrize("scale", ["single_point", "ultra_short"])
def test_stanford_short_horizon_build_configs_enable_imported_image_features(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    scale: str,
):
    monkeypatch.setenv("SOLAR_DATA_ROOT", str(tmp_path))
    stanford = DatasetBuildConfig.from_yaml(
        BUILD_CONFIG_ROOT / f"stanford_{scale}.yaml",
        scale_name=scale,
    ).raw
    hangyan_image = DatasetBuildConfig.from_yaml(
        BUILD_CONFIG_ROOT / f"hangyan_{scale}.yaml",
        scale_name=scale,
    ).raw["image"]
    stanford_image = stanford["image"]

    assert Path(stanford["paths"]["image_feature_path"]) == (
        tmp_path / "stanford" / "processed" / "image_features_physical_sun_flow.csv"
    )
    assert set(stanford_image) == set(hangyan_image)
    assert stanford_image["source_dir"] == str(tmp_path / "stanford" / "image_data")
    for key in set(hangyan_image) - {"source_dir"}:
        assert stanford_image[key] == hangyan_image[key]


def test_build_dataset_help_lists_single_point():
    result = CliRunner().invoke(cli.app, ["build-dataset", "--help"])

    assert result.exit_code == 0
    assert "single_point" in result.stdout


def test_dataset_build_docs_describe_csv_outputs():
    assert "Feature CSV" in (dataset_build_config_module.__doc__ or "")
    assert "Feature CSV" in (cli.build_dataset.__doc__ or "")
    assert "Feature Parquet" not in (dataset_build_config_module.__doc__ or "")
    assert "Feature Parquet" not in (cli.build_dataset.__doc__ or "")


@pytest.mark.parametrize(
    ("scale", "expected_builder"),
    [
        ("single_point", "ultra_short"),
        ("ultra_short", "ultra_short"),
        ("day_ahead", "day_ahead"),
        ("short_term", "day_ahead"),
        ("medium_term", "day_ahead"),
    ],
)
def test_build_dataset_dispatches_to_scale_family_builder(
    monkeypatch: pytest.MonkeyPatch,
    scale: str,
    expected_builder: str,
):
    calls: list[str] = []

    def fake_from_yaml(config_path: Path, *, scale_name: str):
        return SimpleNamespace(
            site_name="test_site",
            scale_name=scale_name,
            raw={"scale": scale_name},
        )

    def fake_ultra_short_builder(raw: dict[str, str]):
        calls.append("ultra_short")
        return {}

    def fake_day_ahead_builder(raw: dict[str, str]):
        calls.append("day_ahead")
        return {}

    monkeypatch.setattr(cli.DatasetBuildConfig, "from_yaml", staticmethod(fake_from_yaml))
    monkeypatch.setattr(cli, "build_ultra_short_dataset", fake_ultra_short_builder)
    monkeypatch.setattr(cli, "build_day_ahead_dataset", fake_day_ahead_builder)

    cli.build_dataset(Path("unused.yaml"), scale)

    assert calls == [expected_builder]


def test_demo_uses_scale_specific_build_configs_and_cli_scale():
    for site in ("hangyan", "stanford"):
        assert run_demo.DATASET_BUILD_CONFIGS[site]["single_point"].name == f"{site}_single_point.yaml"
        assert run_demo.DATASET_BUILD_CONFIGS[site]["ultra_short"].name == f"{site}_ultra_short.yaml"

    assert run_demo.SCALE_TO_BUILD_ARG["single_point"] == "single_point"
    assert "feature CSV" in (run_demo.__doc__ or "")
    assert "feature parquet" not in (run_demo.__doc__ or "").lower()
