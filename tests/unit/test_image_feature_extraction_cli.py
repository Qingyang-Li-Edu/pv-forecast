from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import typer
from PIL import Image
from typer.testing import CliRunner

import solar_power_forecast.cli as forecast_cli


runner = CliRunner()


@pytest.fixture
def private_tmp_candidate_dir():
    with tempfile.TemporaryDirectory(prefix="solar-fisheye-", dir="/private/tmp") as path:
        yield Path(path)


def test_extract_image_features_requires_raw_data_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    config_path = tmp_path / "dataset.yaml"
    config_path.write_text(
        """
project:
  name: test
  scale: single_point
  timezone: Asia/Shanghai
paths:
  image_index_path: /tmp/index.csv
  image_feature_path: /tmp/features.csv
site:
  latitude: 30.0
  longitude: 120.0
  altitude_m: 10.0
time:
  pv_frequency: 1min
split: {}
clear_sky: {}
image:
  enabled: true
  source_dir: ${raw_data_root}/images
""".strip(),
        encoding="utf-8",
    )
    monkeypatch.delenv("RAW_DATA_ROOT", raising=False)

    with pytest.raises(typer.BadParameter, match="RAW_DATA_ROOT"):
        forecast_cli.extract_image_features(config_path, force=True)


def test_extract_image_features_keeps_current_index_when_feature_extraction_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    index_path = tmp_path / "image_index.csv"
    feature_path = tmp_path / "image_features.csv"
    index_path.write_text("current-index\n", encoding="utf-8")
    config_path = tmp_path / "dataset.yaml"
    config_path.write_text(
        f"""
project:
  name: test
  scale: single_point
  timezone: Asia/Shanghai
paths:
  image_index_path: {index_path}
  image_feature_path: {feature_path}
site:
  latitude: 30.0
  longitude: 120.0
  altitude_m: 10.0
time:
  pv_frequency: 1min
split: {{}}
clear_sky: {{}}
image:
  enabled: true
  source_dir: {image_dir}
  sample_frequency: 1min
""".strip(),
        encoding="utf-8",
    )
    next_index = pd.DataFrame(
        {
            "timestamp": [pd.Timestamp("2026-05-10 11:20:00")],
            "source_timestamp": [pd.Timestamp("2026-05-10 11:20:00")],
            "source_path": [str(image_dir / "image.jpg")],
            "source_kind": ["canonical"],
            "duplicate_count": [0],
        }
    )
    monkeypatch.setattr(forecast_cli, "build_timestamped_image_index", lambda *_args, **_kwargs: next_index)

    def fail_extraction(*_args, **_kwargs):
        raise RuntimeError("decode failure")

    monkeypatch.setattr(forecast_cli, "stream_physical_image_features", fail_extraction)

    with pytest.raises(RuntimeError, match="decode failure"):
        forecast_cli.extract_image_features(config_path, force=True)

    assert index_path.read_text(encoding="utf-8") == "current-index\n"


def test_inspect_fisheye_writes_requested_visuals_and_metadata(
    tmp_path: Path,
    private_tmp_candidate_dir: Path,
):
    source_image = tmp_path / "2026-03-02_12-00-00.jpg"
    pixels = np.full((48, 48, 3), 255, dtype=np.uint8)
    Image.fromarray(pixels).save(source_image)
    output_dir = private_tmp_candidate_dir
    config_path = tmp_path / "dataset.yaml"
    config_path.write_text(
        """
project:
  name: test
  scale: single_point
  timezone: Asia/Shanghai
paths: {}
site:
  latitude: 30.0
  longitude: 120.0
  altitude_m: 10.0
time:
  pv_frequency: 1min
split: {}
clear_sky: {}
image:
  enabled: true
  fisheye:
    radius_ratio: 0.47
    output_width: 32
    output_height: 16
    marker_points: null
  sun_roi_radius_px: 4
""".strip(),
        encoding="utf-8",
    )

    result = runner.invoke(
        forecast_cli.app,
        ["inspect-fisheye", str(config_path), str(source_image), str(output_dir)],
    )

    assert result.exit_code == 0, result.output
    for name in ("source_circle.png", "unwrapped.png", "cloud_mask.png", "sun_roi.png", "inspection.json"):
        assert (output_dir / name).is_file()

    metadata = json.loads((output_dir / "inspection.json").read_text(encoding="utf-8"))
    assert metadata["build_config"]["path"] == str(config_path.resolve())
    assert metadata["source_image"]["path"] == str(source_image.resolve())
    assert len(metadata["source_image"]["sha256"]) == 64
    assert metadata["fisheye"]["circle"] == {"cx": 15.5, "cy": 15.5, "radius": 15.04}
    assert metadata["fisheye"]["circle_in_source"] == {"cx": 23.5, "cy": 23.5, "radius": 22.56}
    assert metadata["orientation"] == {
        "projection": "latlon",
        "azimuth_origin": "source_circle_top",
        "azimuth_direction": "clockwise",
        "rotation_degrees": 0.0,
        "flip_horizontal": False,
        "flip_vertical": False,
        "azimuth_offset_degrees": 0.0,
    }
    assert metadata["outputs"]["cloud_mask"] == str((output_dir / "cloud_mask.png").resolve())

    with Image.open(source_image) as image:
        source_pixels = np.asarray(image.convert("RGB"))
    visual_paths = {
        "source_circle.png": ((48, 48, 3), "RGB"),
        "unwrapped.png": ((16, 32, 3), "RGB"),
        "cloud_mask.png": ((16, 32), "L"),
        "sun_roi.png": ((16, 32, 3), "RGB"),
    }
    visuals: dict[str, np.ndarray] = {}
    for name, (shape, mode) in visual_paths.items():
        visual_path = output_dir / name
        assert visual_path.stat().st_size > 0
        with Image.open(visual_path) as image:
            assert image.mode == mode
            pixels = np.asarray(image)
        assert pixels.shape == shape
        assert pixels.size > 0
        visuals[name] = pixels

    source_circle_pixels = visuals["source_circle.png"]
    unwrapped_pixels = visuals["unwrapped.png"]
    cloud_mask_pixels = visuals["cloud_mask.png"]
    sun_roi_pixels = visuals["sun_roi.png"]

    assert np.any(unwrapped_pixels)
    assert set(np.unique(cloud_mask_pixels)).issubset({0, 255})
    assert np.any(cloud_mask_pixels == 255)
    assert np.any(source_circle_pixels != source_pixels)
    assert metadata["solar"]["sun_valid"] == 1
    assert np.any(sun_roi_pixels != unwrapped_pixels)


def test_inspect_fisheye_cli_rejects_user_temp_candidate_without_writing_artifacts(tmp_path: Path):
    source_image = tmp_path / "2026-03-02_12-00-00.jpg"
    Image.fromarray(np.full((48, 48, 3), 255, dtype=np.uint8)).save(source_image)
    config_path = tmp_path / "dataset.yaml"
    config_path.write_text(
        """
project:
  name: test
  scale: single_point
  timezone: Asia/Shanghai
paths: {}
site:
  latitude: 30.0
  longitude: 120.0
  altitude_m: 10.0
time:
  pv_frequency: 1min
split: {}
clear_sky: {}
image:
  enabled: true
  fisheye:
    radius_ratio: 0.47
    output_width: 32
    output_height: 16
    marker_points: null
""".strip(),
        encoding="utf-8",
    )
    output_dir = tmp_path / "candidate-inspection"
    artifact_names = ("source_circle.png", "unwrapped.png", "cloud_mask.png", "sun_roi.png", "inspection.json")

    result = runner.invoke(
        forecast_cli.app,
        ["inspect-fisheye", str(config_path), str(source_image), str(output_dir)],
    )

    assert result.exit_code != 0
    assert "must be under /private/tmp" in result.output
    assert not output_dir.exists()
    assert all(not (output_dir / name).exists() for name in artifact_names)


def test_inspect_fisheye_cli_rejects_external_root_without_raw_data_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.delenv("RAW_DATA_ROOT", raising=False)
    monkeypatch.delenv("SOLAR_DATA_ROOT", raising=False)
    monkeypatch.delenv("SOLAR_OUTPUT_ROOT", raising=False)
    output_dir = Path("/Volumes/ExtDrive/cloud_eye/stanford") / f"m0-inspection-{tmp_path.name}"
    assert not output_dir.exists()

    result = runner.invoke(
        forecast_cli.app,
        ["inspect-fisheye", str(tmp_path / "missing.yaml"), str(tmp_path / "missing.jpg"), str(output_dir)],
    )

    assert result.exit_code != 0
    assert "outside protected" in result.output
    assert not output_dir.exists()


def test_inspect_fisheye_cli_rejects_any_external_drive_path_without_writing_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.delenv("RAW_DATA_ROOT", raising=False)
    monkeypatch.delenv("SOLAR_DATA_ROOT", raising=False)
    monkeypatch.delenv("SOLAR_OUTPUT_ROOT", raising=False)
    output_dir = Path("/Volumes/ExtDrive/another-path/inspection")
    artifact_names = ("source_circle.png", "unwrapped.png", "cloud_mask.png", "sun_roi.png", "inspection.json")
    assert not output_dir.exists()

    result = runner.invoke(
        forecast_cli.app,
        ["inspect-fisheye", str(tmp_path / "missing.yaml"), str(tmp_path / "missing.jpg"), str(output_dir)],
    )

    assert result.exit_code != 0
    assert "outside protected" in result.output
    assert not output_dir.exists()
    assert all(not (output_dir / name).exists() for name in artifact_names)


def test_inspect_fisheye_cli_rejects_configured_output_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    protected_output_root = tmp_path / "configured-output"
    output_dir = protected_output_root / "inspection"
    monkeypatch.setenv("SOLAR_OUTPUT_ROOT", str(protected_output_root))

    result = runner.invoke(
        forecast_cli.app,
        ["inspect-fisheye", str(tmp_path / "missing.yaml"), str(tmp_path / "missing.jpg"), str(output_dir)],
    )

    assert result.exit_code != 0
    assert "outside protected" in result.output
    assert not output_dir.exists()


def test_inspect_fisheye_cli_rejects_configured_data_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    protected_data_root = tmp_path / "candidate-data"
    output_dir = protected_data_root / "inspection"
    source_image = tmp_path / "2026-03-02_12-00-00.jpg"
    config_path = tmp_path / "dataset.yaml"
    Image.fromarray(np.full((48, 48, 3), 255, dtype=np.uint8)).save(source_image)
    config_path.write_text(
        """
project:
  name: test
  scale: single_point
  timezone: Asia/Shanghai
paths: {}
site:
  latitude: 30.0
  longitude: 120.0
  altitude_m: 10.0
time:
  pv_frequency: 1min
split: {}
clear_sky: {}
image:
  enabled: true
  fisheye:
    radius_ratio: 0.47
    output_width: 32
    output_height: 16
    marker_points: null
""".strip(),
        encoding="utf-8",
    )
    monkeypatch.setenv("SOLAR_DATA_ROOT", str(protected_data_root))
    assert not output_dir.exists()

    result = runner.invoke(
        forecast_cli.app,
        ["inspect-fisheye", str(config_path), str(source_image), str(output_dir)],
    )

    assert result.exit_code != 0
    assert "outside protected" in result.output
    assert not output_dir.exists()


def test_inspect_fisheye_cli_rejects_project_tree_without_writing_artifacts(tmp_path: Path):
    project_root = Path(forecast_cli.__file__).resolve().parents[2]
    protected_dirs = (
        project_root,
        project_root / "src",
        project_root / ".git" / f"m0-fisheye-{tmp_path.name}",
    )
    artifact_names = ("source_circle.png", "unwrapped.png", "cloud_mask.png", "sun_roi.png", "inspection.json")

    for output_dir in protected_dirs:
        before = {name: (output_dir / name).exists() for name in artifact_names}
        result = runner.invoke(
            forecast_cli.app,
            ["inspect-fisheye", str(tmp_path / "missing.yaml"), str(tmp_path / "missing.jpg"), str(output_dir)],
        )

        assert result.exit_code != 0
        assert "outside protected" in result.output
        assert {name: (output_dir / name).exists() for name in artifact_names} == before

    assert not protected_dirs[2].exists()


def test_inspect_fisheye_cli_rejects_nonempty_candidate_directory(
    tmp_path: Path,
    private_tmp_candidate_dir: Path,
):
    source_image = tmp_path / "2026-03-02_12-00-00.jpg"
    Image.fromarray(np.full((48, 48, 3), 255, dtype=np.uint8)).save(source_image)
    config_path = tmp_path / "dataset.yaml"
    config_path.write_text(
        """
project:
  name: test
  scale: single_point
  timezone: Asia/Shanghai
paths: {}
site:
  latitude: 30.0
  longitude: 120.0
  altitude_m: 10.0
time:
  pv_frequency: 1min
split: {}
clear_sky: {}
image:
  enabled: true
  fisheye:
    radius_ratio: 0.47
    output_width: 32
    output_height: 16
    marker_points: null
""".strip(),
        encoding="utf-8",
    )
    output_dir = private_tmp_candidate_dir
    sentinel = output_dir / "existing.txt"
    sentinel.write_text("keep", encoding="utf-8")
    artifact_names = ("source_circle.png", "unwrapped.png", "cloud_mask.png", "sun_roi.png", "inspection.json")
    before = {name: (output_dir / name).exists() for name in artifact_names}

    result = runner.invoke(
        forecast_cli.app,
        ["inspect-fisheye", str(config_path), str(source_image), str(output_dir)],
    )

    assert result.exit_code != 0
    assert "must be empty" in result.output
    assert sentinel.read_text(encoding="utf-8") == "keep"
    assert {name: (output_dir / name).exists() for name in artifact_names} == before


def test_inspect_fisheye_cli_rejects_candidate_file_without_writing_artifacts(
    tmp_path: Path,
    private_tmp_candidate_dir: Path,
):
    output_dir = private_tmp_candidate_dir / "candidate-output"
    output_dir.write_text("keep", encoding="utf-8")
    artifact_names = ("source_circle.png", "unwrapped.png", "cloud_mask.png", "sun_roi.png", "inspection.json")

    result = runner.invoke(
        forecast_cli.app,
        ["inspect-fisheye", str(tmp_path / "missing.yaml"), str(tmp_path / "missing.jpg"), str(output_dir)],
    )

    assert result.exit_code == 2
    assert "must be a directory" in result.output
    assert output_dir.read_text(encoding="utf-8") == "keep"
    assert all(not (output_dir / name).exists() for name in artifact_names)


def test_inspect_fisheye_allows_private_tmp_candidate_path(tmp_path: Path):
    output_dir = Path("/private/tmp") / f"solar-fisheye-{tmp_path.name}"

    assert forecast_cli._fisheye_inspection_output_dir(output_dir) == output_dir.resolve()


def test_inspect_fisheye_rejects_formal_and_raw_output_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    project_root = Path(forecast_cli.__file__).resolve().parents[2]
    with pytest.raises(ValueError, match="protected path"):
        forecast_cli._fisheye_inspection_output_dir(project_root / "data" / "fisheye-inspection")
    with pytest.raises(ValueError, match="protected path"):
        forecast_cli._fisheye_inspection_output_dir(project_root / "outputs" / "fisheye-inspection")

    configured_data_root = tmp_path / "configured-data"
    monkeypatch.setenv("SOLAR_DATA_ROOT", str(configured_data_root))
    with pytest.raises(ValueError, match="protected path"):
        forecast_cli._fisheye_inspection_output_dir(configured_data_root / "fisheye-inspection")

    raw_root = tmp_path / "external-raw"
    monkeypatch.setenv("RAW_DATA_ROOT", str(raw_root))
    with pytest.raises(ValueError, match="protected path"):
        forecast_cli._fisheye_inspection_output_dir(raw_root / "fisheye-inspection")
