"""Common-test-set evaluation across the five forecast scales."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from solar_power_forecast.evaluation import (
    COMMON_TEST_SCALES,
    evaluate_common_test_set,
    resolve_candidate_common_test_inputs,
    write_common_test_evaluation,
)
from solar_power_forecast.inference.model_package_manifest import ModelManifest, save_model_manifest


TARGET_TIMES = (
    pd.Timestamp("2026-07-20 10:00"),
    pd.Timestamp("2026-07-20 11:00"),
    pd.Timestamp("2026-07-20 23:00"),
)


def _records(scale: str, error_kw: float, *, include_extra: bool = False) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    targets = (50.0, 60.0, 0.0)
    generation_flags = (True, True, False)
    for target_time, target, is_generation_time in zip(
        TARGET_TIMES,
        targets,
        generation_flags,
        strict=True,
    ):
        for horizon_min, stale in ((30, True), (15, False)):
            prediction = target + (25.0 if stale else error_kw)
            if stale:
                lower, upper = target + 20.0, target + 30.0
            elif target_time == TARGET_TIMES[0]:
                lower, upper = target - 5.0, target + 5.0
            else:
                lower, upper = target + 1.0, target + 5.0
            rows.append(
                {
                    "run_id": "run-1",
                    "site": "hangyan",
                    "scale": scale,
                    "timezone": "Asia/Shanghai",
                    "issue_time": target_time - pd.Timedelta(minutes=horizon_min),
                    "target_time": target_time,
                    "horizon_min": horizon_min,
                    "target": target,
                    "pred_power": prediction,
                    "pred_p10": lower,
                    "pred_p90": upper,
                    "is_generation_time": is_generation_time,
                }
            )
    if include_extra:
        extra_target = pd.Timestamp("2026-07-20 12:00")
        rows.append(
            {
                "run_id": "run-1",
                "site": "hangyan",
                "scale": scale,
                "timezone": "Asia/Shanghai",
                "issue_time": extra_target - pd.Timedelta(minutes=15),
                "target_time": extra_target,
                "horizon_min": 15,
                "target": 70.0,
                "pred_power": 70.0,
                "pred_p10": 65.0,
                "pred_p90": 75.0,
                "is_generation_time": True,
            }
        )
    return pd.DataFrame(rows)


def _five_scale_records() -> dict[str, pd.DataFrame]:
    return {
        scale: _records(scale, float(index), include_extra=index == 1)
        for index, scale in enumerate(COMMON_TEST_SCALES, start=1)
    }


def _write_candidate_package(
    root: Path,
    *,
    run_id: str,
    site: str,
    scale: str,
    capacity_kw: float = 100.0,
) -> Path:
    package_dir = root / "candidates" / run_id / "lightgbm" / scale / site
    model_dir = package_dir / "model"
    artifacts_dir = package_dir / "artifacts"
    logs_dir = package_dir / "logs"
    model_dir.mkdir(parents=True)
    artifacts_dir.mkdir()
    logs_dir.mkdir()
    model_files = {"point": "point.joblib", "p10": "p10.joblib", "p90": "p90.joblib"}
    manifest = ModelManifest(
        model_name="lightgbm",
        model_type="lightgbm",
        architecture="multi_horizon_unified",
        site_name=site,
        scale_name=scale,
        plant_id=site,
        prediction_length=1,
        horizon_minutes=[15],
        freq="15min",
        capacity_kw=capacity_kw,
        csi_clip_max=1.25,
        pred_csi_clip_max=1.25,
        gate_threshold_kw=0.1,
        required_feature_columns=[],
        required_request_columns=[],
        model_files=model_files,
        run_id=run_id,
        timezone="Asia/Shanghai",
    )
    save_model_manifest(manifest, model_dir)
    for filename in model_files.values():
        (model_dir / filename).touch()
    _records(scale, 1.0).to_parquet(artifacts_dir / "prediction_records.parquet", index=False)
    for filename in (
        "training_summary.json",
        "feature_importance.csv",
        "prediction_records.csv",
        "metrics.json",
    ):
        (artifacts_dir / filename).touch()
    (logs_dir / "train.log").touch()
    return artifacts_dir / "prediction_records.parquet"


def test_common_test_uses_latest_issue_strict_intersection_and_generation_rows() -> None:
    result = evaluate_common_test_set(_five_scale_records(), capacity_kw=100.0)

    assert result["selection"] == "latest_issue_per_target_time"
    assert result["common_target_times"] == 3
    assert result["generation_target_times"] == 2
    assert [row["scale"] for row in result["metrics"]] == list(COMMON_TEST_SCALES)
    for index, row in enumerate(result["metrics"], start=1):
        assert row["n_rows"] == 2
        assert row["rmse_kw"] == pytest.approx(float(index))
        assert row["accuracy_pct"] == pytest.approx(100.0 - index)
        assert row["interval_nominal_coverage"] == pytest.approx(0.8)
        assert row["interval_coverage"] == pytest.approx(0.5)
        assert row["mean_interval_width_kw"] == pytest.approx(7.0)
        assert row["interpolated_target_rows"] == 0


def test_common_test_marks_interpolated_targets_and_reports_observed_score() -> None:
    records = _five_scale_records()
    for frame in records.values():
        frame["is_interpolated_target"] = 0
        latest = (frame["target_time"] == TARGET_TIMES[0]) & (frame["horizon_min"] == 15)
        frame.loc[latest, "is_interpolated_target"] = 1

    result = evaluate_common_test_set(records, capacity_kw=100.0)

    assert result["pv_interpolation"] == {
        "target_contains_linear_interpolation": True,
        "interpolated_target_times": 1,
        "observed_target_times": 2,
        "formal_target_population": "observed_only",
        "all_target_metrics_role": "coverage_diagnostic",
    }
    assert all(row["interpolated_target_rows"] == 1 for row in result["metrics"])


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("target", 51.0, "target.*inconsistent"),
        ("is_generation_time", False, "generation.*inconsistent"),
    ],
)
def test_common_test_rejects_cross_scale_fact_mismatch(
    column: str,
    value: object,
    message: str,
) -> None:
    records = _five_scale_records()
    frame = records["medium_term"]
    latest = (frame["target_time"] == TARGET_TIMES[0]) & (frame["horizon_min"] == 15)
    frame.loc[latest, column] = value

    with pytest.raises(ValueError, match=message):
        evaluate_common_test_set(records, capacity_kw=100.0)


def test_common_test_rejects_missing_scale_and_empty_intersection() -> None:
    missing = _five_scale_records()
    missing.pop("medium_term")
    with pytest.raises(ValueError, match="five forecast scales"):
        evaluate_common_test_set(missing, capacity_kw=100.0)

    disjoint = _five_scale_records()
    disjoint["medium_term"] = disjoint["medium_term"].assign(
        target_time=lambda frame: frame["target_time"] + pd.Timedelta(days=1),
        issue_time=lambda frame: frame["issue_time"] + pd.Timedelta(days=1),
    )
    with pytest.raises(ValueError, match="no common target_time"):
        evaluate_common_test_set(disjoint, capacity_kw=100.0)


def test_write_common_test_evaluation_reads_parquet_and_writes_json_csv(tmp_path: Path) -> None:
    parquet_inputs: dict[str, Path] = {}
    for scale, frame in _five_scale_records().items():
        path = tmp_path / f"{scale}.parquet"
        frame.to_parquet(path, index=False)
        parquet_inputs[scale] = path

    paths = write_common_test_evaluation(
        parquet_inputs,
        run_id="run-1",
        site="hangyan",
        capacity_kw=100.0,
        output_root=tmp_path / "outputs",
    )

    expected_dir = tmp_path / "outputs" / "candidates" / "run-1" / "evaluation" / "hangyan"
    assert paths == {
        "csv": expected_dir / "common_test_metrics.csv",
        "json": expected_dir / "common_test_metrics.json",
    }
    csv_values = pd.read_csv(paths["csv"])
    json_values = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert csv_values["scale"].tolist() == list(COMMON_TEST_SCALES)
    assert json_values["run_id"] == "run-1"
    assert json_values["site"] == "hangyan"
    assert json_values["metrics"] == csv_values.to_dict(orient="records")
    assert not list(expected_dir.glob("*.html"))
    assert not list(expected_dir.glob("*.png"))


def test_resolve_candidate_common_test_inputs_validates_five_packages(tmp_path: Path) -> None:
    run_id = "run-1"
    expected = {
        scale: _write_candidate_package(
            tmp_path / "outputs",
            run_id=run_id,
            site="hangyan",
            scale=scale,
        )
        for scale in COMMON_TEST_SCALES
    }

    records, capacity_kw = resolve_candidate_common_test_inputs(
        run_id=run_id,
        site="hangyan",
        output_root=tmp_path / "outputs",
    )

    assert records == expected
    assert capacity_kw == 100.0


def test_resolve_candidate_common_test_inputs_rejects_inconsistent_capacity(tmp_path: Path) -> None:
    run_id = "run-1"
    for scale in COMMON_TEST_SCALES:
        _write_candidate_package(
            tmp_path / "outputs",
            run_id=run_id,
            site="hangyan",
            scale=scale,
            capacity_kw=101.0 if scale == "medium_term" else 100.0,
        )

    with pytest.raises(ValueError, match="inconsistent capacity_kw"):
        resolve_candidate_common_test_inputs(
            run_id=run_id,
            site="hangyan",
            output_root=tmp_path / "outputs",
        )


def test_resolve_candidate_common_test_inputs_requires_every_package(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="single_point"):
        resolve_candidate_common_test_inputs(
            run_id="run-1",
            site="hangyan",
            output_root=tmp_path / "outputs",
        )
