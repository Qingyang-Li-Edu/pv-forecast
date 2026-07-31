"""End-to-end contract test for one isolated training candidate package."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from solar_power_forecast.configs import (
    ArtifactConfig,
    DataSourceConfig,
    ForecastProfileConfig,
    ModelSpecConfig,
    PipelineConfig,
)
from solar_power_forecast.inference import (
    OnlineInferenceRequest,
    OnlineInferenceTask,
    run_online_inference,
)
from solar_power_forecast.inference.model_package_manifest import load_model_manifest
from solar_power_forecast.pipeline import PVForecastPipeline


RUN_ID = "pipeline-e2e-v1"
SITE = "hangyan"
SCALE = "day_ahead"
HORIZONS = (15, 30)
PREDICTION_HEADS = ("pred_p10", "pred_power", "pred_p90")
PARITY_TOLERANCE = 1e-10
ROOT = Path(__file__).resolve().parents[2]


def _config(tmp_path: Path, dataset_path: Path) -> PipelineConfig:
    return PipelineConfig(
        site_name=SITE,
        scale_name=SCALE,
        data=DataSourceConfig(
            path=str(dataset_path),
            site=SITE,
            plant_id="synthetic-plant",
            freq="15min",
            timezone="Asia/Shanghai",
            capacity_kw=100.0,
            csi_clip_max=1.5,
            pred_csi_clip_max=1.5,
            gate_threshold_kw=0.5,
        ),
        scale=ForecastProfileConfig(
            name=SCALE,
            freq="15min",
            horizon_minutes=HORIZONS,
            prediction_length=len(HORIZONS),
        ),
        model=ModelSpecConfig(
            name="lightgbm",
            architecture="single_model",
            target_type="direct_csi",
            random_state=7,
            params={
                "n_estimators": 8,
                "learning_rate": 0.1,
                "num_leaves": 7,
                "min_child_samples": 1,
                "min_data_in_bin": 1,
                "random_state": 7,
                "n_jobs": 1,
                "verbose": -1,
            },
            features=("signal", "csi_issue"),
        ),
        output=ArtifactConfig(
            run_id=RUN_ID,
            root_dir=str(tmp_path / "outputs"),
        ),
        raw={"test": "isolated-pipeline-e2e"},
    )


def _split_frame(split: str, rows_per_horizon: int) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    split_offset = {"train": 0, "validation": 1_000, "test": 2_000}[split]
    start = pd.Timestamp("2026-01-01 08:00:00") + pd.Timedelta(minutes=split_offset)
    for horizon in HORIZONS:
        for index in range(rows_per_horizon):
            issue_time = start + pd.Timedelta(minutes=index)
            signal = float((index % 7) / 10.0 + horizon / 1_000.0)
            csi_issue = float(0.30 + (index % 5) / 50.0)
            csi_target = 0.25 + signal * 0.50
            rows.append(
                {
                    "split": split,
                    "issue_time": issue_time,
                    "target_time": issue_time + pd.Timedelta(minutes=horizon),
                    "horizon_min": horizon,
                    "signal": signal,
                    "csi_issue": csi_issue,
                    "csi_target": csi_target,
                    "p_clear_target": 80.0,
                    "target": csi_target * 80.0,
                    "is_generation_time": True,
                }
            )
    return pd.DataFrame(rows)


def _write_synthetic_dataset(path: Path) -> pd.DataFrame:
    frame = pd.concat(
        [
            _split_frame("train", rows_per_horizon=16),
            _split_frame("validation", rows_per_horizon=4),
            _split_frame("test", rows_per_horizon=1),
        ],
        ignore_index=True,
    )
    frame.to_csv(path, index=False)
    return frame


def test_lightgbm_pipeline_builds_isolated_candidate_with_online_parity(tmp_path: Path) -> None:
    dataset_path = tmp_path / "synthetic_training.csv"
    source = _write_synthetic_dataset(dataset_path)
    config = _config(tmp_path, dataset_path)

    result = PVForecastPipeline(config).run()

    candidate_dir = (
        tmp_path
        / "outputs"
        / "candidates"
        / RUN_ID
        / "lightgbm"
        / SCALE
        / SITE
    )
    assert result.output_dir == candidate_dir
    assert result.run_id == RUN_ID
    assert not hasattr(result, "forecast")
    assert result.model_path == candidate_dir / "model" / "point_model.joblib"
    assert result.manifest_path == candidate_dir / "model" / "model_manifest.json"
    assert result.prediction_records_csv_path == candidate_dir / "artifacts" / "prediction_records.csv"
    assert result.prediction_records_parquet_path == candidate_dir / "artifacts" / "prediction_records.parquet"
    assert result.metrics_path == candidate_dir / "artifacts" / "metrics.json"

    required_paths = (
        result.model_path,
        result.manifest_path,
        result.prediction_records_csv_path,
        result.prediction_records_parquet_path,
        result.metrics_path,
        result.training_summary_path,
        result.feature_importance_path,
        candidate_dir / "logs" / "train.log",
    )
    assert all(path is not None and path.is_file() for path in required_paths)

    manifest_values = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    manifest = load_model_manifest(candidate_dir / "model")
    assert manifest.manifest_version == manifest_values["manifest_version"] == 3
    assert manifest.run_id == RUN_ID
    assert manifest.architecture == "single_model"
    assert set(manifest.model_files) == {"p10", "point", "p90"}
    assert all((candidate_dir / "model" / relative_path).is_file() for relative_path in manifest.model_files.values())

    records_csv = pd.read_csv(result.prediction_records_csv_path)
    records = pd.read_parquet(result.prediction_records_parquet_path)
    assert len(records_csv) == len(records) == len(HORIZONS)
    assert {
        "issue_time",
        "target_time",
        "horizon_min",
        "target",
        *PREDICTION_HEADS,
        "dataset_sha256",
        "model_manifest_sha256",
    }.issubset(records.columns)
    assert (records["pred_p10"] <= records["pred_power"]).all()
    assert (records["pred_power"] <= records["pred_p90"]).all()
    core_prediction_columns = [
        "issue_time",
        "target_time",
        "horizon_min",
        "target",
        *PREDICTION_HEADS,
    ]
    csv_core = records_csv[core_prediction_columns].copy()
    parquet_core = records[core_prediction_columns].copy()
    for frame in (csv_core, parquet_core):
        frame["issue_time"] = pd.to_datetime(frame["issue_time"])
        frame["target_time"] = pd.to_datetime(frame["target_time"])
        frame.sort_values(["issue_time", "horizon_min"], inplace=True)
        frame.reset_index(drop=True, inplace=True)
    pd.testing.assert_frame_equal(
        csv_core,
        parquet_core,
        check_dtype=False,
        check_exact=False,
        rtol=0.0,
        atol=PARITY_TOLERANCE,
    )

    metrics = json.loads(result.metrics_path.read_text(encoding="utf-8"))
    assert {
        "raw_generation_time",
        "east_china_rule",
        "latest_available",
        "horizon_curve",
    }.issubset(metrics)
    assert metrics["raw_generation_time"]["n_rows"] == len(HORIZONS)
    train_log = (candidate_dir / "logs" / "train.log").read_text(encoding="utf-8")
    assert "Saved model manifest file=model_manifest.json" in train_log
    assert ".tmp-" not in train_log
    assert str(tmp_path) not in train_log

    test_rows = source.loc[source["split"] == "test"].copy()
    request = OnlineInferenceRequest(
        request_id="pipeline-e2e-parity",
        plant_id=config.data.plant_id,
        task=OnlineInferenceTask(
            forecast_scale=SCALE,
            prediction_length=len(HORIZONS),
            freq=config.scale.freq,
        ),
        history_features=test_rows.to_dict(orient="records"),
    )
    online = pd.DataFrame(
        run_online_inference(request, model_path=candidate_dir / "model").forecast
    )
    key_columns = ["issue_time", "target_time", "horizon_min"]
    for frame in (records, online):
        frame["issue_time"] = pd.to_datetime(frame["issue_time"])
        frame["target_time"] = pd.to_datetime(frame["target_time"])
        frame["horizon_min"] = frame["horizon_min"].astype(int)
    parity = records[key_columns + list(PREDICTION_HEADS)].merge(
        online[key_columns + list(PREDICTION_HEADS)],
        on=key_columns,
        how="inner",
        validate="one_to_one",
        suffixes=("_offline", "_online"),
    )
    assert len(parity) == len(HORIZONS)
    for head in PREDICTION_HEADS:
        np.testing.assert_allclose(
            parity[f"{head}_online"],
            parity[f"{head}_offline"],
            rtol=0.0,
            atol=PARITY_TOLERANCE,
        )


def test_pipeline_code_is_orchestration_only() -> None:
    pipeline_text = (ROOT / "src/solar_power_forecast/pipeline/training_pipeline.py").read_text(
        encoding="utf-8"
    )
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


def test_package_imports() -> None:
    for module in [
        "solar_power_forecast",
        "solar_power_forecast.configs",
        "solar_power_forecast.pipeline",
        "solar_power_forecast.inference",
        "solar_power_forecast.models",
        "solar_power_forecast.features",
    ]:
        importlib.import_module(module)
