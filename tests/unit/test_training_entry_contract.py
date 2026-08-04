from __future__ import annotations

from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from typer.testing import CliRunner

import solar_power_forecast.cli as cli_module
import solar_power_forecast.pipeline.training_pipeline as pipeline_module
import solar_power_forecast.pipeline.training_pipeline as runner_module
from solar_power_forecast.pipeline.training_pipeline import (
    MultiScaleForecastRunner,
    PipelineRunResult,
    PVForecastPipeline,
)


def _result(tmp_path: Path, *, site: str = "stanford", scale: str = "day_ahead") -> PipelineRunResult:
    output_dir = tmp_path / "outputs" / "candidates" / "retrain-v1" / "lightgbm" / scale / site
    return PipelineRunResult(
        site_name=site,
        scale_name=scale,
        run_id="retrain-v1",
        metrics={
            "raw_generation_time": {"rmse_kw": 1.25, "accuracy_pct": 95.0, "n_rows": 12},
            "east_china_rule": {
                "status": "applicable",
                "summary": {"rmse_kw": 1.5, "accuracy_pct": 94.0, "n_rows": 10},
            },
            "latest_available": {
                "summary": {"rmse_kw": 1.0, "accuracy_pct": 96.0, "n_rows": 8},
            },
        },
        output_dir=output_dir,
        summary={"prediction_rows": 12, "split_counts": {"test": 12}},
        model_path=output_dir / "model" / "model.joblib",
        manifest_path=output_dir / "model" / "model_manifest.json",
        prediction_records_csv_path=output_dir / "artifacts" / "prediction_records.csv",
        prediction_records_parquet_path=output_dir / "artifacts" / "prediction_records.parquet",
        metrics_path=output_dir / "artifacts" / "metrics.json",
        training_summary_path=output_dir / "artifacts" / "training_summary.json",
        feature_importance_path=output_dir / "artifacts" / "feature_importance.csv",
    )


def test_pipeline_run_result_is_lightweight() -> None:
    field_names = {field.name for field in fields(PipelineRunResult)}

    assert {"site_name", "scale_name", "run_id", "metrics", "summary", "output_dir"} <= field_names
    assert {"forecast", "train_data", "test_data", "forecast_csv_path", "forecast_parquet_path"}.isdisjoint(
        field_names
    )


def test_pipeline_run_returns_pipeline_run_result(monkeypatch, tmp_path: Path) -> None:
    output_dir = tmp_path / "candidate"
    output_dir.mkdir()
    dataset_path = tmp_path / "dataset.csv"
    dataset_path.write_text("test fixture", encoding="utf-8")
    dataset_build_manifest = tmp_path / "dataset_manifest.json"
    dataset_build_manifest.write_text(
        '{"configured_test_dates": ["2026-01-01"], "actual_test_target_dates": ["2026-01-01"], "missing_test_target_dates": [], "unexpected_test_target_dates": []}',
        encoding="utf-8",
    )
    manifest_path = output_dir / "model" / "model_manifest.json"
    records_csv = output_dir / "artifacts" / "prediction_records.csv"
    records_parquet = output_dir / "artifacts" / "prediction_records.parquet"
    metrics_path = output_dir / "artifacts" / "metrics.json"
    model_path = output_dir / "model" / "model.joblib"
    for path in (manifest_path, records_csv, records_parquet, metrics_path, model_path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()

    config = SimpleNamespace(
        site_name="stanford",
        scale=SimpleNamespace(name="medium_term"),
        data=SimpleNamespace(
            path=str(dataset_path),
            timezone="Asia/Shanghai",
            capacity_kw=30.1,
            issue_hours_local=(8, 20),
        ),
        evaluation=SimpleNamespace(
            train_splits=("train",),
            validation_splits=("validation",),
            test_splits=("test",),
        ),
        output=SimpleNamespace(
            run_id="retrain-v1",
            metrics_filename="metrics.json",
            feature_importance_filename="feature_importance.csv",
        ),
    )
    dataset = pd.DataFrame(
        {
            "split": ["train", "validation", "test"],
            "issue_time": pd.to_datetime(["2026-01-01 08:00"] * 3),
            "target_time": pd.to_datetime(["2026-01-01 08:15"] * 3),
            "horizon_min": [15, 15, 15],
            "target": [1.0, 1.0, 1.0],
            "pred_power": [1.0, 1.0, 1.0],
            "pred_p10": [0.5, 0.5, 0.5],
            "pred_p90": [1.5, 1.5, 1.5],
            "is_generation_time": [True, True, True],
        }
    )

    class FakeForecaster:
        interval_calibration = {"method": "lightgbm_quantile"}

        def __init__(self, _config):
            pass

        def fit(self, train, validation):
            assert len(train) == len(validation) == 1

        def predict(self, test):
            return test.copy()

        def save(self, _output_dir):
            return {"model": model_path}

        def required_feature_columns(self):
            return ["csi_issue"]

    pipeline = PVForecastPipeline(config)
    monkeypatch.setattr(pipeline, "_prepare_output_dir", lambda: output_dir)
    monkeypatch.setattr(pipeline, "_publish_output_dir", lambda _working_dir: output_dir)
    monkeypatch.setattr(pipeline, "_attach_train_log", lambda _path: None)
    monkeypatch.setattr(pipeline, "_detach_train_log", lambda _state: None)
    monkeypatch.setattr(pipeline, "_load_dataset", lambda: dataset.copy())
    monkeypatch.setattr(pipeline, "_dataset_manifest_path", lambda _path: dataset_build_manifest)
    monkeypatch.setattr(
        pipeline,
        "_audit_medium_term_coverage",
        lambda *_args, **_kwargs: {"complete": True},
    )
    monkeypatch.setattr(pipeline, "_sha256", lambda _path: "sha256")
    monkeypatch.setattr(pipeline, "_config_sha256", lambda: "config-sha256")
    saved_metrics = {}

    def fake_save_run_outputs(_output, _records, metrics):
        saved_metrics.update(metrics)
        return {
            "prediction_records_csv_path": records_csv,
            "prediction_records_parquet_path": records_parquet,
            "metrics_path": metrics_path,
        }

    monkeypatch.setattr(pipeline, "_save_run_outputs", fake_save_run_outputs)
    monkeypatch.setattr(pipeline_module, "PVLightGBMForecaster", FakeForecaster)
    monkeypatch.setattr(
        pipeline_module,
        "build_model_manifest",
        lambda *_args, **_kwargs: SimpleNamespace(
            dataset_sha256="sha256", dataset_manifest_sha256="manifest-sha256"
        ),
    )
    monkeypatch.setattr(pipeline_module, "save_model_manifest", lambda *_args, **_kwargs: manifest_path)
    monkeypatch.setattr(pipeline_module, "normalise_prediction_records", lambda frame, **_kwargs: frame)
    evaluation_kwargs = {}

    def fake_evaluate_training_records(*_args, **kwargs):
        evaluation_kwargs.update(kwargs)
        return {"raw_generation_time": {"rmse_kw": 0.0}}

    monkeypatch.setattr(pipeline_module, "evaluate_training_records", fake_evaluate_training_records)

    result = pipeline.run()

    assert isinstance(result, PipelineRunResult)
    assert result.run_id == "retrain-v1"
    assert result.summary == {
        "prediction_rows": 1,
        "split_counts": {"train": 1, "validation": 1, "test": 1},
    }
    assert result.prediction_records_parquet_path == records_parquet
    assert evaluation_kwargs["issue_hours_local"] == config.data.issue_hours_local
    assert evaluation_kwargs["expected_target_dates"] == ("2026-01-01",)
    assert saved_metrics["medium_term_coverage_audit"] == {"complete": True}


def _medium_term_audit_pipeline(site_name: str) -> PVForecastPipeline:
    return PVForecastPipeline(
        SimpleNamespace(
            site_name=site_name,
            scale=SimpleNamespace(name="medium_term"),
            data=SimpleNamespace(timezone=None, issue_hours_local=(8, 20)),
            evaluation=SimpleNamespace(test_splits=("test",)),
        )
    )


def _incomplete_medium_term_test_rows() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "split": ["test"],
            "issue_time": pd.to_datetime(["2026-07-19 08:00"]),
            "target_time": pd.to_datetime(["2026-07-20 00:00"]),
            "horizon_min": [960],
        }
    )


def test_medium_term_preflight_warns_incomplete_stanford_coverage() -> None:
    pipeline = _medium_term_audit_pipeline("stanford")

    audit = pipeline._audit_medium_term_coverage(
        _incomplete_medium_term_test_rows(),
        test_target_dates=("2026-07-20",),
    )
    assert audit is not None
    assert not audit["complete"]


def test_medium_term_preflight_keeps_incomplete_hangyan_audit() -> None:
    pipeline = _medium_term_audit_pipeline("hangyan")

    audit = pipeline._audit_medium_term_coverage(
        _incomplete_medium_term_test_rows(),
        test_target_dates=("2026-07-20",),
    )

    assert audit is not None
    assert audit["complete"] is False
    assert audit["complete_batch_count"] == 0


def test_multi_scale_runner_uses_pipeline_run_result(monkeypatch, tmp_path: Path) -> None:
    expected = _result(tmp_path)
    monkeypatch.setattr(runner_module.PipelineConfig, "from_yaml", lambda _path: object())
    monkeypatch.setattr(
        runner_module,
        "PVForecastPipeline",
        lambda _config: SimpleNamespace(run=lambda: expected),
    )

    results = MultiScaleForecastRunner([tmp_path / "stanford_day_ahead.yaml"]).run()

    assert results == {"stanford_day_ahead": expected}


def test_run_config_displays_current_metrics_and_artifact_paths(monkeypatch, tmp_path: Path) -> None:
    expected = _result(tmp_path)
    config = SimpleNamespace(site_name=expected.site_name, scale_name=expected.scale_name)
    monkeypatch.setattr(cli_module.PipelineConfig, "from_yaml", lambda _path: config)
    monkeypatch.setattr(
        cli_module,
        "PVForecastPipeline",
        lambda _config: SimpleNamespace(run=lambda: expected),
    )

    invocation = CliRunner().invoke(cli_module.app, ["run-config", str(tmp_path / "config.yaml")])

    assert invocation.exit_code == 0, invocation.output
    assert "raw_generation_time.rmse_kw" in invocation.output
    assert "east_china_rule.accuracy_pct" in invocation.output
    assert "latest_available.accuracy_pct" in invocation.output
    assert "prediction_records_parquet" in invocation.output
    assert "model" in invocation.output
    assert "baf" not in invocation.output.lower()
    assert "mha" not in invocation.output.lower()
    assert "smart_persistence" not in invocation.output


def test_multi_run_displays_current_metric_summary(monkeypatch, tmp_path: Path) -> None:
    expected = _result(tmp_path)
    monkeypatch.setattr(
        cli_module,
        "MultiScaleForecastRunner",
        lambda _paths: SimpleNamespace(run=lambda: {"stanford_day_ahead": expected}),
    )

    invocation = CliRunner().invoke(cli_module.app, ["multi-run", str(tmp_path / "config.yaml")])

    assert invocation.exit_code == 0, invocation.output
    assert "RMSE" in invocation.output
    assert "East China" in invocation.output
    assert "Latest" in invocation.output
    assert "Available" in invocation.output
    assert "retrain-v1" in invocation.output
    assert "BAF" not in invocation.output
    assert "MHA" not in invocation.output


def test_evaluate_common_test_cli_writes_candidate_metrics(
    monkeypatch,
    tmp_path: Path,
) -> None:
    output_root = tmp_path / "outputs"
    records = {"single_point": tmp_path / "single_point.parquet"}
    expected_paths = {
        "csv": output_root / "candidates" / "retrain-v1" / "evaluation" / "stanford" / "common_test_metrics.csv",
        "json": output_root / "candidates" / "retrain-v1" / "evaluation" / "stanford" / "common_test_metrics.json",
    }
    resolved = {}

    def resolve_inputs(**kwargs):
        resolved.update(kwargs)
        return records, 30.1

    written = {}

    def write_metrics(records_by_scale, **kwargs):
        written["records"] = records_by_scale
        written.update(kwargs)
        return expected_paths

    monkeypatch.setattr(cli_module, "resolve_candidate_common_test_inputs", resolve_inputs)
    monkeypatch.setattr(cli_module, "write_common_test_evaluation", write_metrics)

    invocation = CliRunner().invoke(
        cli_module.app,
        [
            "evaluate-common-test",
            "retrain-v1",
            "stanford",
            "--output-root",
            str(output_root),
        ],
    )

    assert invocation.exit_code == 0, invocation.output
    assert resolved == {
        "run_id": "retrain-v1",
        "site": "stanford",
        "output_root": output_root,
    }
    assert written == {
        "records": records,
        "run_id": "retrain-v1",
        "site": "stanford",
        "capacity_kw": 30.1,
        "output_root": output_root,
    }
    assert "common_test_metrics.csv" in invocation.output


def test_load_dataset_uses_compact_dtypes_without_unnecessary_copy(
    monkeypatch,
    tmp_path: Path,
) -> None:
    dataset_path = tmp_path / "dataset.csv"
    pd.DataFrame(
        {
            "split": ["train", "test"],
            "issue_time": ["2026-01-01 08:00:00", "2026-01-01 08:15:00"],
            "target_time": ["2026-01-01 08:15:00", "2026-01-01 08:30:00"],
            "horizon_min": [15, 15],
            "target": [1.0, 2.0],
            "csi_target": [0.5, 0.6],
            "csi_issue": [0.4, 0.5],
            "p_clear_target": [3.0, 4.0],
            "is_generation_time": [True, True],
            "signal": [0.1, 0.2],
        }
    ).to_csv(dataset_path, index=False)
    config = SimpleNamespace(
        data=SimpleNamespace(path=str(dataset_path), issue_hours_local=(8,)),
        model=SimpleNamespace(features=("signal",)),
        scale=SimpleNamespace(horizon_minutes=(15,)),
    )
    pipeline = PVForecastPipeline(config)
    read_calls = []
    source_read_csv = pd.read_csv

    def tracked_read_csv(*args, **kwargs):
        frame = source_read_csv(*args, **kwargs)
        read_calls.append((kwargs, frame))
        return frame

    monkeypatch.setattr(pipeline_module.pd, "read_csv", tracked_read_csv)

    loaded = pipeline._load_dataset()

    payload_kwargs, payload_frame = next(
        (kwargs, frame) for kwargs, frame in read_calls if "dtype" in kwargs
    )
    assert loaded is payload_frame
    assert payload_kwargs["parse_dates"] == ["issue_time", "target_time"]
    assert payload_kwargs["dtype"] == {
        "target": "float32",
        "csi_target": "float32",
        "csi_issue": "float32",
        "p_clear_target": "float32",
        "signal": "float32",
        "horizon_min": "int32",
        "is_generation_time": "bool",
        "split": "category",
    }
    assert str(loaded["split"].dtype) == "category"
    assert loaded["horizon_min"].dtype == "int32"
    assert loaded["is_generation_time"].dtype == "bool"
    assert loaded["signal"].dtype == "float32"


def test_load_dataset_copies_only_when_configuration_filters_rows(tmp_path: Path) -> None:
    dataset_path = tmp_path / "dataset.csv"
    pd.DataFrame(
        {
            "split": ["train", "test"],
            "issue_time": ["2026-01-01 08:00:00", "2026-01-01 09:00:00"],
            "target_time": ["2026-01-01 08:15:00", "2026-01-01 09:30:00"],
            "horizon_min": [15, 30],
            "target": [1.0, 2.0],
            "csi_target": [0.5, 0.6],
            "csi_issue": [0.4, 0.5],
            "p_clear_target": [3.0, 4.0],
            "is_generation_time": [True, True],
            "signal": [0.1, 0.2],
        }
    ).to_csv(dataset_path, index=False)
    config = SimpleNamespace(
        data=SimpleNamespace(path=str(dataset_path), issue_hours_local=(8,)),
        model=SimpleNamespace(features=("signal",)),
        scale=SimpleNamespace(horizon_minutes=(15,)),
    )

    loaded = PVForecastPipeline(config)._load_dataset()

    assert len(loaded) == 1
    assert loaded.iloc[0]["horizon_min"] == 15
