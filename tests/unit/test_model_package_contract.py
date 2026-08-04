from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from solar_power_forecast.configs import (
    ArtifactConfig,
    DataSourceConfig,
    ForecastProfileConfig,
    ModelSpecConfig,
    PipelineConfig,
)
from solar_power_forecast.inference.model_package_manifest import (
    build_model_manifest,
    save_model_manifest,
)
from solar_power_forecast.inference.online_inference import (
    OnlineInferenceRequest,
    OnlineInferenceTask,
    run_online_inference,
)
from solar_power_forecast.models.lightgbm_training import PVLightGBMForecaster


ARCHITECTURES = ("single_model", "multi_horizon_unified", "per_horizon")


def _config(architecture: str, tmp_path: Path) -> PipelineConfig:
    if architecture == "per_horizon":
        scale_name = "single_point"
        horizons = (1, 2)
        freq = "1min"
        target_type = "residual"
    elif architecture == "multi_horizon_unified":
        scale_name = "ultra_short"
        horizons = (15, 30)
        freq = "15min"
        target_type = "residual"
    else:
        scale_name = "day_ahead"
        horizons = (15, 30)
        freq = "15min"
        target_type = "direct_csi"

    return PipelineConfig(
        site_name="test_site",
        scale_name=scale_name,
        data=DataSourceConfig(
            path=str(tmp_path / "dataset.csv"),
            site="test_site",
            plant_id="test_plant",
            freq=freq,
            timezone="Asia/Shanghai",
            capacity_kw=100.0,
            csi_clip_max=1.5,
            pred_csi_clip_max=1.5,
            gate_threshold_kw=0.5,
        ),
        scale=ForecastProfileConfig(
            name=scale_name,
            freq=freq,
            horizon_minutes=horizons,
            prediction_length=len(horizons),
        ),
        model=ModelSpecConfig(
            architecture=architecture,
            target_type=target_type,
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
            scaling_enabled=architecture == "multi_horizon_unified",
            scaling_columns=("signal",) if architecture == "multi_horizon_unified" else (),
        ),
        output=ArtifactConfig(run_id="model-package-v1", root_dir=str(tmp_path / "outputs")),
        raw={"test": "model-package-contract"},
    )


def _frame(config: PipelineConfig, split: str, rows_per_horizon: int) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    start = pd.Timestamp("2026-01-01 08:00:00")
    for horizon in config.scale.horizon_minutes:
        for index in range(rows_per_horizon):
            signal = float((index % 7) / 10.0 + horizon / 1000.0)
            csi_issue = float(0.30 + (index % 5) / 50.0)
            if config.model.architecture == "per_horizon":
                residual = 0.20 if split == "train" else 0.0
                csi_target = csi_issue + residual
            else:
                csi_target = 0.25 + signal * 0.50
            issue_time = start + pd.Timedelta(minutes=index)
            rows.append(
                {
                    "split": split,
                    "issue_time": issue_time,
                    "target_time": issue_time + pd.Timedelta(minutes=horizon),
                    "horizon_min": int(horizon),
                    "signal": signal,
                    "csi_issue": csi_issue,
                    "csi_target": csi_target,
                    "p_clear_target": 80.0,
                    "target": csi_target * 80.0,
                    "is_generation_time": True,
                }
            )
    return pd.DataFrame(rows)


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_training_rejects_empty_validation(
    architecture: str,
    tmp_path: Path,
) -> None:
    config = _config(architecture, tmp_path)
    train = _frame(config, "train", rows_per_horizon=4)

    with pytest.raises(ValueError, match="validation"):
        PVLightGBMForecaster(config).fit(train, train.iloc[0:0])


def test_per_horizon_training_summary_traces_all_phase_one_heads(tmp_path: Path) -> None:
    config = _config("per_horizon", tmp_path)
    train = _frame(config, "train", rows_per_horizon=24)
    validation = _frame(config, "validation", rows_per_horizon=8)
    package_dir = tmp_path / "per_horizon_summary"

    PVLightGBMForecaster(config).fit(train, validation).save(package_dir)

    summary = json.loads(
        (package_dir / "artifacts" / "training_summary.json").read_text(encoding="utf-8")
    )
    best_iterations = summary["best_iterations"]
    assert set(best_iterations) == {str(horizon) for horizon in config.scale.horizon_minutes}
    assert all(isinstance(heads, dict) for heads in best_iterations.values())
    for heads in best_iterations.values():
        assert set(heads) == {"p10", "point", "p90"}
        assert all(type(iteration) is int and iteration > 0 for iteration in heads.values())


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_saved_triplet_matches_online_predictions(
    architecture: str,
    tmp_path: Path,
) -> None:
    config = _config(architecture, tmp_path)
    train = _frame(config, "train", rows_per_horizon=24)
    validation = _frame(config, "validation", rows_per_horizon=8)
    test = _frame(config, "test", rows_per_horizon=1)
    numeric_columns = ("signal", "csi_issue", "csi_target", "p_clear_target", "target")
    for frame in (train, validation, test):
        for column in numeric_columns:
            frame[column] = frame[column].astype("float32")

    forecaster = PVLightGBMForecaster(config).fit(train, validation)
    offline = forecaster.predict(test)
    package_dir = tmp_path / architecture
    model_paths = forecaster.save(package_dir)
    model_dir = package_dir / "model"
    manifest = build_model_manifest(
        config,
        required_feature_columns=forecaster.required_feature_columns(),
        model_files={key: str(path.relative_to(model_dir)) for key, path in model_paths.items()},
        scaler_files={
            key: str(path.relative_to(model_dir))
            for key, path in forecaster.scaler_files.items()
        },
        fallback_routes=forecaster.fallback_routes,
        run_id=config.output.run_id,
        dataset_sha256="dataset-sha256",
        dataset_manifest_sha256="dataset-manifest-sha256",
        config_sha256="config-sha256",
        split_counts={"train": len(train), "validation": len(validation), "test": len(test)},
        test_target_dates=["2026-01-01"],
        interval_calibration=forecaster.interval_calibration,
    )
    manifest_path = save_model_manifest(manifest, model_dir)

    if architecture == "per_horizon":
        expected_model_keys = {
            f"h{horizon}.{head}"
            for horizon in config.scale.horizon_minutes
            for head in ("p10", "point", "p90")
        }
        assert manifest.fallback_routes == {"1": "smart_persistence", "2": "smart_persistence"}
    else:
        expected_model_keys = {"p10", "point", "p90"}
    assert set(manifest.model_files) == expected_model_keys
    assert all((model_dir / relative_path).is_file() for relative_path in manifest.model_files.values())
    assert manifest.scaler_files == (
        {"features": "feature_scalers.joblib"}
        if architecture == "multi_horizon_unified"
        else {}
    )
    assert manifest.random_seed == 7
    assert manifest.test_target_dates == ["2026-01-01"]
    assert manifest.interval_method == "lightgbm_quantile"
    assert datetime.fromisoformat(manifest.created_at_utc).tzinfo is not None
    assert "interval_offsets" not in json.loads(manifest_path.read_text(encoding="utf-8"))

    request = OnlineInferenceRequest(
        request_id=f"parity-{architecture}",
        plant_id=config.data.plant_id,
        task=OnlineInferenceTask(
            forecast_scale=config.scale.name,
            prediction_length=config.scale.prediction_length,
            freq=config.scale.freq,
        ),
        history_features=test.to_dict(orient="records"),
    )
    response = run_online_inference(request, model_path=model_dir)
    online = pd.DataFrame(response.forecast)
    offline = offline.sort_values("horizon_min").reset_index(drop=True)
    online = online.sort_values("horizon_min").reset_index(drop=True)

    np.testing.assert_allclose(
        online[["pred_p10", "pred_power", "pred_p90"]].to_numpy(float),
        offline[["pred_p10", "pred_power", "pred_p90"]].to_numpy(float),
        rtol=0.0,
        atol=1e-10,
    )
    assert (online["pred_p10"] <= online["pred_power"]).all()
    assert (online["pred_power"] <= online["pred_p90"]).all()
    if architecture == "per_horizon":
        assert online["single_point_route"].tolist() == offline["single_point_route"].tolist()


def test_manifest_rejects_missing_prediction_head(tmp_path: Path) -> None:
    config = _config("single_model", tmp_path)

    with pytest.raises(ValueError, match="model_files"):
        build_model_manifest(
            config,
            required_feature_columns=list(config.model.features),
            model_files={"point": "point_model.joblib"},
            run_id=config.output.run_id,
        )
