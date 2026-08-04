from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from solar_power_forecast.pipeline.training_pipeline import PVForecastPipeline


def _pipeline(tmp_path: Path) -> PVForecastPipeline:
    config = SimpleNamespace(
        site_name="hangyan",
        scale=SimpleNamespace(name="day_ahead"),
        model=SimpleNamespace(name="lightgbm"),
        output=SimpleNamespace(
            root_dir=str(tmp_path / "outputs"),
            run_id="candidate-v1",
            train_log_filename="train.log",
        ),
    )
    return PVForecastPipeline(config)


def test_prepare_uses_unique_sibling_directory_without_exposing_candidate(tmp_path: Path) -> None:
    pipeline = _pipeline(tmp_path)
    final_dir = pipeline._output_dir()

    working_dir = pipeline._prepare_output_dir()

    assert not final_dir.exists()
    assert working_dir.parent == final_dir.parent
    assert working_dir.name.startswith(f".{final_dir.name}.tmp-")
    assert {path.name for path in working_dir.iterdir()} == {"model", "artifacts", "logs"}


def test_prepare_rejects_even_empty_existing_candidate_directory(tmp_path: Path) -> None:
    pipeline = _pipeline(tmp_path)
    final_dir = pipeline._output_dir()
    final_dir.mkdir(parents=True)

    with pytest.raises(FileExistsError, match="will not be overwritten"):
        pipeline._prepare_output_dir()

    assert final_dir.is_dir()
    assert not list(final_dir.iterdir())


def test_publish_atomically_renames_complete_working_package(tmp_path: Path) -> None:
    pipeline = _pipeline(tmp_path)
    final_dir = pipeline._output_dir()
    working_dir = pipeline._prepare_output_dir()
    marker = working_dir / "model" / "model_manifest.json"
    marker.write_text("complete", encoding="utf-8")

    published_dir = pipeline._publish_output_dir(working_dir)

    assert published_dir == final_dir
    assert not working_dir.exists()
    assert (final_dir / "model" / "model_manifest.json").read_text(encoding="utf-8") == "complete"


def test_run_failure_cleans_working_package_and_allows_same_run_id_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pipeline = _pipeline(tmp_path)
    final_dir = pipeline._output_dir()

    def fail_load():
        raise RuntimeError("training failed")

    monkeypatch.setattr(pipeline, "_load_dataset", fail_load)

    for _ in range(2):
        with pytest.raises(RuntimeError, match="training failed"):
            pipeline.run()
        assert not final_dir.exists()
        assert not list(final_dir.parent.glob(f".{final_dir.name}.tmp-*"))
