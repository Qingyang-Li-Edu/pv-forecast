"""Focused checks for the candidate release verifier."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor

import solar_power_forecast.cli as cli_module
from solar_power_forecast.evaluation.release_validation import (
    SCALES,
    SITES,
    _nwp_temporal_contract_check,
    promote_candidate,
    verify_candidate_run,
    write_candidate_verification,
)
from solar_power_forecast.inference.model_package_manifest import ModelManifest, save_model_manifest
from solar_power_forecast.models.lightgbm_training import PVGroupModel
from typer.testing import CliRunner


RUN_ID = "candidate-verification-fixture"
LONG_NWP_SCALES = {"day_ahead", "short_term", "medium_term"}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _model(value: float) -> PVGroupModel:
    estimator = DummyRegressor(strategy="constant", constant=value)
    estimator.fit([[0.0]], [value])
    return PVGroupModel(
        name="fixture",
        features=["signal", "p_clear_target"],
        model=estimator,
        target_type="direct_csi",
    )


def _dataset_rows(*, scale: str, use_validation_window: bool) -> pd.DataFrame:
    test_issue = pd.Timestamp("2026-01-02 08:00:00")
    validation_issue = pd.Timestamp("2026-01-01 08:00:00")
    rows: list[dict[str, object]] = []
    test_horizons = [15] if use_validation_window else [15, 30]
    for split, issue, horizons in (
        ("test", test_issue, test_horizons),
        ("validation", validation_issue, [15, 30]),
    ):
        for horizon in horizons:
            row: dict[str, object] = {
                "split": split,
                "issue_time": issue,
                "target_time": issue + pd.Timedelta(minutes=horizon),
                "horizon_min": horizon,
                "signal": 1.0,
                "p_clear_target": 100.0,
            }
            if scale in LONG_NWP_SCALES:
                row.update(
                    {
                        "nwp_forecast_run_time": issue,
                        "nwp_lead_minutes": float(horizon),
                        "nwp_model": "fixture_issued_nwp",
                    }
                )
            rows.append(row)
    return pd.DataFrame(rows)


def _write_package(
    root: Path,
    *,
    site: str,
    scale: str,
    use_validation_window: bool,
) -> None:
    dataset_path = root / "data" / site / "dataset" / f"{scale}.csv"
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    dataset = _dataset_rows(scale=scale, use_validation_window=use_validation_window)
    dataset.to_csv(dataset_path, index=False)

    build_manifest = root / "outputs" / "dataset_build" / site / scale / "manifest.json"
    build_manifest.parent.mkdir(parents=True, exist_ok=True)
    build_payload: dict[str, object] = {}
    if scale in LONG_NWP_SCALES:
        build_payload["nwp_temporal_contract"] = {
            "status": "satisfied",
            "required_columns": [
                "issue_time",
                "target_time",
                "forecast_run_time",
                "lead_minutes",
                "model",
            ],
        }
    build_manifest.write_text(json.dumps(build_payload), encoding="utf-8")

    package = root / "outputs" / "candidates" / RUN_ID / "lightgbm" / scale / site
    model_dir = package / "model"
    artifacts = package / "artifacts"
    logs = package / "logs"
    model_dir.mkdir(parents=True)
    artifacts.mkdir()
    logs.mkdir()
    model_files = {}
    for name, value in (("p10", 0.1), ("point", 0.2), ("p90", 0.3)):
        filename = f"{name}.joblib"
        joblib.dump(_model(value), model_dir / filename)
        model_files[name] = filename
    manifest = ModelManifest(
        model_name="lightgbm",
        model_type="lightgbm",
        architecture="single_model",
        site_name=site,
        scale_name=scale,
        plant_id=site,
        prediction_length=2,
        horizon_minutes=[15, 30],
        freq="15min",
        capacity_kw=100.0,
        csi_clip_max=1.25,
        pred_csi_clip_max=1.25,
        gate_threshold_kw=0.5,
        required_feature_columns=["signal", "p_clear_target"],
        required_request_columns=["issue_time", "target_time", "horizon_min", "signal", "p_clear_target"],
        model_files=model_files,
        run_id=RUN_ID,
        data_path=str(dataset_path),
        dataset_sha256=_sha256(dataset_path),
        dataset_manifest_sha256=_sha256(build_manifest),
        config_sha256="fixture",
        timezone="Asia/Shanghai",
    )
    manifest_path = save_model_manifest(manifest, model_dir)
    test = dataset.loc[dataset["split"] == "test"].copy()
    test["site"] = site
    test["scale"] = scale
    test["run_id"] = RUN_ID
    test["timezone"] = "Asia/Shanghai"
    test["target"] = 20.0
    test["pred_p10"] = 10.0
    test["pred_power"] = 20.0
    test["pred_p90"] = 30.0
    test["is_generation_time"] = True
    test["dataset_sha256"] = manifest.dataset_sha256
    test["dataset_manifest_sha256"] = manifest.dataset_manifest_sha256
    test["model_manifest_sha256"] = _sha256(manifest_path)
    test.to_csv(artifacts / "prediction_records.csv", index=False)
    test.to_parquet(artifacts / "prediction_records.parquet", index=False)
    (artifacts / "training_summary.json").write_text("{}", encoding="utf-8")
    (artifacts / "feature_importance.csv").write_text("feature,importance\nsignal,1\n", encoding="utf-8")
    (artifacts / "metrics.json").write_text("{}", encoding="utf-8")
    (logs / "train.log").write_text("fixture\n", encoding="utf-8")


def _write_ten_packages(tmp_path: Path) -> Path:
    for site in SITES:
        for scale in SCALES:
            _write_package(
                tmp_path,
                site=site,
                scale=scale,
                use_validation_window=(site, scale) == ("hangyan", "medium_term"),
            )
    return tmp_path / "outputs"


def test_candidate_verification_checks_ten_packages_and_validation_replay(tmp_path: Path) -> None:
    output_root = _write_ten_packages(tmp_path)

    report, path = write_candidate_verification(run_id=RUN_ID, output_root=output_root)

    assert report["status"] == "passed"
    assert path == output_root / "candidates" / RUN_ID / "evaluation" / "candidate_verification.json"
    assert json.loads(path.read_text(encoding="utf-8"))["status"] == "passed"
    assert len(report["packages"]) == 10
    hangyan_medium = next(
        package
        for package in report["packages"]
        if package["site"] == "hangyan" and package["scale"] == "medium_term"
    )
    parity = hangyan_medium["checks"]["online_offline_parity"]
    assert parity["status"] == "validation_parity_only"
    assert parity["mode"] == "validation_independent_model_replay"
    assert parity["rows"] == 2
    assert hangyan_medium["checks"]["nwp_input_contract"]["ok"] is True


def test_candidate_verification_rejects_prediction_interval_contract(tmp_path: Path) -> None:
    output_root = _write_ten_packages(tmp_path)
    records_path = (
        output_root
        / "candidates"
        / RUN_ID
        / "lightgbm"
        / "day_ahead"
        / "stanford"
        / "artifacts"
        / "prediction_records.parquet"
    )
    records = pd.read_parquet(records_path)
    records.loc[0, "pred_p10"] = 25.0
    records.to_parquet(records_path, index=False)

    report = verify_candidate_run(run_id=RUN_ID, output_root=output_root)

    assert report["status"] == "failed"
    package = next(
        value
        for value in report["packages"]
        if value["site"] == "stanford" and value["scale"] == "day_ahead"
    )
    assert package["checks"]["prediction_records"]["interval_order_failure_rows"] == 1


def test_candidate_verification_rejects_dataset_hash_drift(tmp_path: Path) -> None:
    output_root = _write_ten_packages(tmp_path)
    dataset_path = tmp_path / "data" / "stanford" / "dataset" / "short_term.csv"
    dataset_path.write_text(dataset_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")

    report = verify_candidate_run(run_id=RUN_ID, output_root=output_root)

    package = next(
        value
        for value in report["packages"]
        if value["site"] == "stanford" and value["scale"] == "short_term"
    )
    assert package["status"] == "failed"
    assert package["checks"]["dataset_hashes"]["ok"] is False
    assert "dataset_sha256 does not match current dataset" in package["errors"]


def test_candidate_verification_rejects_legacy_long_horizon_without_nwp_input_evidence(tmp_path: Path) -> None:
    output_root = _write_ten_packages(tmp_path)
    build_manifest = output_root / "dataset_build" / "stanford" / "short_term" / "manifest.json"
    build_manifest.write_text("{}", encoding="utf-8")

    report = verify_candidate_run(run_id=RUN_ID, output_root=output_root)

    package = next(
        value
        for value in report["packages"]
        if value["site"] == "stanford" and value["scale"] == "short_term"
    )
    nwp = package["checks"]["nwp_input_contract"]
    assert package["status"] == "failed"
    assert nwp["ok"] is False
    assert "long-horizon dataset lacks nwp_input_contract evidence" in nwp["errors"]


def test_issued_nwp_release_check_rejects_a_lead_time_mismatch(tmp_path: Path) -> None:
    output_root = _write_ten_packages(tmp_path)
    dataset_path = tmp_path / "data" / "hangyan" / "dataset" / "day_ahead.csv"
    dataset = pd.read_csv(dataset_path)
    dataset.loc[0, "nwp_lead_minutes"] = 5.0
    dataset.to_csv(dataset_path, index=False)

    check = _nwp_temporal_contract_check(
        dataset_path,
        build_manifest_path=output_root / "dataset_build" / "hangyan" / "day_ahead" / "manifest.json",
        scale="day_ahead",
    )

    assert check["ok"] is False
    assert check["lead_mismatch_rows"] == 1
    assert "issued-NWP lead_minutes mismatch rows=1" in check["errors"]


def test_promote_candidate_writes_only_a_verified_current_pointer(tmp_path: Path) -> None:
    output_root = _write_ten_packages(tmp_path)

    payload, current_path = promote_candidate(run_id=RUN_ID, output_root=output_root)

    saved = json.loads(current_path.read_text(encoding="utf-8"))
    assert current_path == output_root / "models" / "current.json"
    assert saved == payload
    assert saved["schema_version"] == 1
    assert saved["run_id"] == RUN_ID
    assert saved["verification"]["path"] == (
        f"candidates/{RUN_ID}/evaluation/candidate_verification.json"
    )
    verification_path = output_root / saved["verification"]["path"]
    assert saved["verification"]["sha256"] == _sha256(verification_path)
    assert len(saved["packages"]) == 2
    assert sum(len(scales) for scales in saved["packages"].values()) == 10
    assert saved["packages"]["stanford"]["medium_term"]["model_dir"] == (
        f"candidates/{RUN_ID}/lightgbm/medium_term/stanford/model"
    )
    stanford_medium_manifest = output_root / saved["packages"]["stanford"]["medium_term"]["model_dir"] / "model_manifest.json"
    assert saved["packages"]["stanford"]["medium_term"]["model_manifest_sha256"] == _sha256(stanford_medium_manifest)


def test_promote_candidate_keeps_current_pointer_when_verification_fails(tmp_path: Path) -> None:
    output_root = _write_ten_packages(tmp_path)
    current_path = output_root / "models" / "current.json"
    current_path.parent.mkdir(parents=True)
    sentinel = '{"run_id": "previous"}\n'
    current_path.write_text(sentinel, encoding="utf-8")
    dataset_path = tmp_path / "data" / "hangyan" / "dataset" / "day_ahead.csv"
    dataset_path.write_text(dataset_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="cannot be promoted"):
        promote_candidate(run_id=RUN_ID, output_root=output_root)

    assert current_path.read_text(encoding="utf-8") == sentinel


def test_verify_candidate_cli_uses_release_verifier(monkeypatch, tmp_path: Path) -> None:
    output_root = tmp_path / "outputs"
    report_path = output_root / "candidates" / RUN_ID / "evaluation" / "candidate_verification.json"
    received: dict[str, object] = {}

    def fake_verifier(**kwargs):
        received.update(kwargs)
        return {"status": "passed"}, report_path

    monkeypatch.setattr(cli_module, "write_candidate_verification", fake_verifier)

    result = CliRunner().invoke(
        cli_module.app,
        ["verify-candidate", RUN_ID, "--output-root", str(output_root)],
    )

    assert result.exit_code == 0, result.output
    assert received == {
        "run_id": RUN_ID,
        "output_root": output_root,
        "tolerance_kw": 1e-10,
    }
    assert "report=" in result.output
    assert "candidate_verification.json" in result.output


def test_promote_candidate_cli_uses_promotion_function(monkeypatch, tmp_path: Path) -> None:
    output_root = tmp_path / "outputs"
    current_path = output_root / "models" / "current.json"
    received: dict[str, object] = {}

    def fake_promotion(**kwargs):
        received.update(kwargs)
        return {"run_id": RUN_ID}, current_path

    monkeypatch.setattr(cli_module, "promote_candidate", fake_promotion)

    result = CliRunner().invoke(
        cli_module.app,
        ["promote-candidate", RUN_ID, "--output-root", str(output_root)],
    )

    assert result.exit_code == 0, result.output
    assert received == {
        "run_id": RUN_ID,
        "output_root": output_root,
        "tolerance_kw": 1e-10,
    }
    assert "current_model=" in result.output
