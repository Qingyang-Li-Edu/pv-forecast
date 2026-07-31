"""Verification for the fixed two-site, five-scale candidate release."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from solar_power_forecast.inference import (
    OnlineInferenceRequest,
    OnlineInferenceTask,
    run_online_inference,
)
from solar_power_forecast.inference.model_package_manifest import ModelManifest, load_model_manifest
from solar_power_forecast.models.lightgbm_training import PVGroupModel


SITES = ("hangyan", "stanford")
SCALES = ("single_point", "ultra_short", "day_ahead", "short_term", "medium_term")
_LONG_NWP_SCALES = frozenset({"day_ahead", "short_term", "medium_term"})
_NWP_FEATURE_COLUMNS = (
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
_HISTORICAL_FORECAST_API = "https://historical-forecast-api.open-meteo.com/v1/forecast"
_HISTORICAL_FORECAST_MODEL = "ecmwf_ifs"
_HEADS = ("p10", "point", "p90")
_PREDICTIONS = ("pred_p10", "pred_power", "pred_p90")
_RECORD_COLUMNS = {
    "site", "scale", "run_id", "timezone", "issue_time", "target_time", "horizon_min",
    "target", "pred_power", "pred_p10", "pred_p90", "is_generation_time", "split",
    "dataset_sha256", "dataset_manifest_sha256", "model_manifest_sha256",
}
_PACKAGE_FILES = (
    "model/model_manifest.json", "artifacts/prediction_records.csv",
    "artifacts/prediction_records.parquet", "artifacts/training_summary.json",
    "artifacts/feature_importance.csv", "artifacts/metrics.json", "logs/train.log",
)


def verify_candidate_run(
    *,
    run_id: str,
    output_root: str | Path = "outputs",
    tolerance_kw: float = 1e-10,
) -> dict[str, Any]:
    """Verify all ten required packages and return a JSON-safe release report."""
    if not run_id.strip():
        raise ValueError("Candidate verification requires a non-empty run_id")
    if not np.isfinite(tolerance_kw) or tolerance_kw < 0:
        raise ValueError("Candidate verification tolerance_kw must be finite and non-negative")

    root = Path(output_root).expanduser()
    run_root = root / "candidates" / run_id
    project_root = root.resolve().parent
    expected = {(site, scale) for site in SITES for scale in SCALES}
    actual = _package_pairs(run_root)
    packages = [
        _verify_package(
            run_root / "lightgbm" / scale / site,
            run_id=run_id,
            site=site,
            scale=scale,
            project_root=project_root,
            tolerance_kw=float(tolerance_kw),
        )
        for site in SITES
        for scale in SCALES
    ]
    statuses = {package["status"] for package in packages}
    status = "passed" if actual == expected and statuses == {"passed"} else "failed"
    if status == "failed" and "incomplete" in statuses:
        status = "incomplete"
    return {
        "run_id": run_id,
        "status": status,
        "tolerance_kw": float(tolerance_kw),
        "package_directory_contract": {
            "ok": actual == expected,
            "expected_count": len(expected),
            "actual_count": len(actual),
            "missing": _pair_list(expected - actual),
            "unexpected": _pair_list(actual - expected),
        },
        "packages": packages,
    }


def write_candidate_verification(
    *,
    run_id: str,
    output_root: str | Path = "outputs",
    tolerance_kw: float = 1e-10,
) -> tuple[dict[str, Any], Path]:
    """Verify and atomically save the release report under the candidate."""
    report = verify_candidate_run(
        run_id=run_id,
        output_root=output_root,
        tolerance_kw=tolerance_kw,
    )
    path = Path(output_root) / "candidates" / run_id / "evaluation" / "candidate_verification.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)
    return report, path


def promote_candidate(
    *,
    run_id: str,
    output_root: str | Path = "outputs",
    tolerance_kw: float = 1e-10,
) -> tuple[dict[str, Any], Path]:
    """Publish a verified ten-package candidate as the current model pointer."""
    report, verification_path = write_candidate_verification(
        run_id=run_id,
        output_root=output_root,
        tolerance_kw=tolerance_kw,
    )
    if report["status"] != "passed":
        raise ValueError(
            f"Candidate {run_id} cannot be promoted: verification status={report['status']}"
        )

    root = Path(output_root)
    packages: dict[str, dict[str, dict[str, str]]] = {}
    for site in SITES:
        packages[site] = {}
        for scale in SCALES:
            model_dir = root / "candidates" / run_id / "lightgbm" / scale / site / "model"
            manifest_path = model_dir / "model_manifest.json"
            if not manifest_path.is_file():
                raise FileNotFoundError(f"Verified package model manifest is missing: {manifest_path}")
            packages[site][scale] = {
                "model_dir": model_dir.relative_to(root).as_posix(),
                "model_manifest_sha256": _sha256(manifest_path),
            }

    current_path = root / "models" / "current.json"
    payload = {
        "schema_version": 1,
        "run_id": run_id,
        "published_at_utc": datetime.now(timezone.utc).isoformat(),
        "packages": packages,
        "verification": {
            "path": verification_path.relative_to(root).as_posix(),
            "sha256": _sha256(verification_path),
        },
    }
    current_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = current_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(current_path)
    return payload, current_path


def _verify_package(
    package_dir: Path,
    *,
    run_id: str,
    site: str,
    scale: str,
    project_root: Path,
    tolerance_kw: float,
) -> dict[str, Any]:
    checks: dict[str, Any] = {}
    errors: list[str] = []
    missing_files = [str(package_dir / name) for name in _PACKAGE_FILES if not (package_dir / name).is_file()]
    checks["package_files"] = {"ok": not missing_files, "missing": missing_files}
    errors.extend(["required package files are missing"] if missing_files else [])

    model_dir = package_dir / "model"
    manifest_path = model_dir / "model_manifest.json"
    manifest: ModelManifest | None = None
    if manifest_path.is_file():
        try:
            manifest = load_model_manifest(model_dir)
        except Exception as exc:
            errors.append(f"model manifest cannot be loaded: {exc}")
    else:
        errors.append("model manifest is missing")
    if manifest is None:
        checks["model_manifest"] = {"ok": False}
        checks["online_offline_parity"] = _not_run()
        return _package_result(site, scale, package_dir, errors, checks)

    try:
        manifest_errors = _manifest_errors(manifest, run_id=run_id, site=site, scale=scale)
    except Exception as exc:
        manifest_errors = [f"model manifest is malformed: {exc}"]
    checks["model_manifest"] = {"ok": not manifest_errors, "errors": manifest_errors}
    errors.extend(manifest_errors)

    try:
        reference_errors = _load_referenced_files(model_dir, manifest)
    except Exception as exc:
        reference_errors = [f"model references cannot be checked: {exc}"]
    checks["referenced_files"] = {"ok": not reference_errors, "errors": reference_errors}
    errors.extend(reference_errors)

    try:
        dataset_check, dataset_path, build_manifest_path = _dataset_hash_check(
            manifest,
            site=site,
            scale=scale,
            project_root=project_root,
        )
    except Exception as exc:
        dataset_check = {"ok": False, "errors": [f"dataset hashes cannot be checked: {exc}"]}
        dataset_path = Path()
        build_manifest_path = None
    checks["dataset_hashes"] = dataset_check
    errors.extend(dataset_check["errors"])

    nwp_check = _nwp_input_contract_check(
        dataset_path,
        build_manifest_path=build_manifest_path,
        scale=scale,
        project_root=project_root,
    )
    checks["nwp_input_contract"] = nwp_check
    errors.extend(nwp_check["errors"])

    records_path = package_dir / "artifacts" / "prediction_records.parquet"
    records: pd.DataFrame | None = None
    if records_path.is_file():
        try:
            records = pd.read_parquet(records_path)
            record_check = _record_contract(
                records,
                manifest=manifest,
                expected_site=site,
                expected_scale=scale,
                expected_run_id=run_id,
                manifest_sha256=_sha256(manifest_path),
            )
        except Exception as exc:
            record_check = {"ok": False, "errors": [f"prediction records cannot be loaded: {exc}"]}
    else:
        record_check = {"ok": False, "errors": ["prediction-record parquet is missing"]}
    checks["prediction_records"] = record_check
    errors.extend(record_check["errors"])

    if not errors and records is not None:
        try:
            parity = _parity_check(
                records,
                manifest=manifest,
                model_dir=model_dir,
                dataset_path=dataset_path,
                site=site,
                scale=scale,
                tolerance_kw=tolerance_kw,
            )
        except Exception as exc:
            parity = {"status": "failed", "accepted": False, "reason": f"parity verification error: {exc}"}
    else:
        parity = _not_run()
    checks["online_offline_parity"] = parity
    if not parity["accepted"]:
        errors.append("online/offline parity did not pass")
    return _package_result(site, scale, package_dir, errors, checks, parity_status=parity["status"])


def _package_result(
    site: str,
    scale: str,
    package_dir: Path,
    errors: list[str],
    checks: dict[str, Any],
    *,
    parity_status: str = "not_run",
) -> dict[str, Any]:
    return {
        "site": site,
        "scale": scale,
        "package_dir": str(package_dir),
        "status": "passed" if not errors else ("incomplete" if parity_status == "not_applicable" else "failed"),
        "errors": list(dict.fromkeys(errors)),
        "checks": checks,
    }


def _manifest_errors(
    manifest: ModelManifest,
    *,
    run_id: str,
    site: str,
    scale: str,
) -> list[str]:
    errors = []
    for field, expected in (("run_id", run_id), ("site_name", site), ("scale_name", scale)):
        if getattr(manifest, field) != expected:
            errors.append(f"manifest {field} mismatch")
    horizons = _horizons(manifest.horizon_minutes)
    try:
        prediction_length = int(manifest.prediction_length)
    except (TypeError, ValueError):
        prediction_length = 0
    if not horizons or len(horizons) != prediction_length:
        errors.append("manifest prediction_length and horizon_minutes mismatch")
    expected_keys = (
        {f"h{horizon}.{head}" for horizon in horizons for head in _HEADS}
        if manifest.architecture == "per_horizon"
        else set(_HEADS)
    )
    if not expected_keys.issubset(set(manifest.model_files)):
        errors.append("manifest model_files are incomplete")
    if manifest.architecture == "per_horizon" and not {str(value) for value in horizons}.issubset(manifest.fallback_routes):
        errors.append("manifest fallback_routes are incomplete")
    for field in ("data_path", "dataset_sha256", "dataset_manifest_sha256", "timezone"):
        if not getattr(manifest, field):
            errors.append(f"manifest {field} is empty")
    return errors


def _load_referenced_files(model_dir: Path, manifest: ModelManifest) -> list[str]:
    errors: list[str] = []
    root = model_dir.resolve()
    for key, relative in {**manifest.model_files, **manifest.scaler_files}.items():
        path = (model_dir / str(relative)).resolve()
        if not _within(path, root):
            errors.append(f"model reference escapes model directory: {key}")
            continue
        if not path.is_file():
            errors.append(f"model reference is missing: {key}")
            continue
        try:
            value = joblib.load(path)
            if key in manifest.model_files and not isinstance(value, PVGroupModel):
                errors.append(f"model reference has unsupported type: {key}")
            del value
        except Exception as exc:
            errors.append(f"model reference cannot be loaded: {key}: {exc}")
    return errors


def _dataset_hash_check(
    manifest: ModelManifest,
    *,
    site: str,
    scale: str,
    project_root: Path,
) -> tuple[dict[str, Any], Path, Path | None]:
    dataset_path = _resolve_path(manifest.data_path, project_root)
    build_path = _build_manifest_path(dataset_path, site=site, scale=scale, project_root=project_root)
    errors: list[str] = []
    dataset_actual = _sha256(dataset_path) if dataset_path.is_file() else ""
    build_actual = _sha256(build_path) if build_path else ""
    if dataset_actual != manifest.dataset_sha256:
        errors.append("dataset_sha256 does not match current dataset")
    if build_actual != manifest.dataset_manifest_sha256:
        errors.append("dataset_manifest_sha256 does not match current build manifest")
    return {
        "ok": not errors,
        "errors": errors,
        "dataset_path": str(dataset_path),
        "dataset_sha256": {"expected": manifest.dataset_sha256, "actual": dataset_actual},
        "dataset_manifest_path": str(build_path) if build_path else None,
        "dataset_manifest_sha256": {"expected": manifest.dataset_manifest_sha256, "actual": build_actual},
    }, dataset_path, build_path


def _nwp_input_contract_check(
    dataset_path: Path,
    *,
    build_manifest_path: Path | None,
    scale: str,
    project_root: Path | None = None,
) -> dict[str, Any]:
    """Validate the declared long-horizon NWP input mode and its evidence."""
    if scale not in _LONG_NWP_SCALES:
        return {"ok": True, "required": False, "errors": []}

    errors: list[str] = []
    payload: dict[str, Any] = {}
    if build_manifest_path is None or not build_manifest_path.is_file():
        errors.append("long-horizon dataset build manifest is missing")
    else:
        try:
            loaded = json.loads(build_manifest_path.read_text(encoding="utf-8"))
            payload = loaded if isinstance(loaded, dict) else {}
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"long-horizon dataset build manifest cannot be read: {exc}")

    contract = payload.get("nwp_input_contract")
    # Accept pre-rename manifests while old candidates remain available for
    # diagnosis. New builders always write nwp_input_contract.
    if not isinstance(contract, dict):
        contract = payload.get("nwp_temporal_contract")
    if not isinstance(contract, dict):
        errors.append("long-horizon dataset lacks nwp_input_contract evidence")
        contract = {}
    elif contract.get("status") not in {"accepted", "satisfied"}:
        errors.append("long-horizon NWP input contract is not accepted")

    record_shape = contract.get("record_shape")
    if record_shape is None:
        declared_columns = contract.get("required_columns")
        if isinstance(declared_columns, list) and {
            "issue_time",
            "target_time",
            "forecast_run_time",
            "lead_minutes",
            "model",
        }.issubset(set(declared_columns)):
            record_shape = "issued_forecast_records"
    if not dataset_path.is_file():
        errors.append("long-horizon dataset is missing for NWP input validation")
        return {
            "ok": False,
            "required": True,
            "errors": list(dict.fromkeys(errors)),
        }

    try:
        header = pd.read_csv(dataset_path, nrows=0)
    except Exception as exc:
        errors.append(f"long-horizon dataset cannot be read for NWP input validation: {exc}")
        return {
            "ok": False,
            "required": True,
            "errors": list(dict.fromkeys(errors)),
        }

    if record_shape == "valid_time_series":
        return _valid_time_nwp_input_check(
            dataset_path,
            header=header,
            contract=contract,
            errors=errors,
            project_root=project_root,
        )
    if record_shape != "issued_forecast_records":
        errors.append(f"unsupported long-horizon NWP record_shape={record_shape!r}")
        return {
            "ok": False,
            "required": True,
            "record_shape": record_shape,
            "errors": list(dict.fromkeys(errors)),
        }

    return _issued_nwp_input_check(dataset_path, header=header, contract=contract, errors=errors)


def _valid_time_nwp_input_check(
    dataset_path: Path,
    *,
    header: pd.DataFrame,
    contract: dict[str, Any],
    errors: list[str],
    project_root: Path | None,
) -> dict[str, Any]:
    """Validate accepted Historical Forecast API valid-time input evidence."""
    required_columns = {"issue_time", "target_time", *_NWP_FEATURE_COLUMNS}
    missing_columns = sorted(required_columns - set(header.columns))
    if missing_columns:
        errors.append(f"long-horizon dataset lacks valid-time NWP columns={missing_columns}")

    if contract.get("source") != "historical_forecast":
        errors.append("valid-time NWP source must be historical_forecast")
    if contract.get("api_url") != _HISTORICAL_FORECAST_API:
        errors.append("valid-time NWP api_url is not the Open-Meteo Historical Forecast API")
    if contract.get("model") != _HISTORICAL_FORECAST_MODEL:
        errors.append("valid-time NWP model must be ecmwf_ifs")
    if contract.get("issued_fields_available") is not False:
        errors.append("valid-time NWP contract must declare issued_fields_available=false")
    join_keys = contract.get("join_keys", contract.get("join_key"))
    if join_keys != ["target_time"]:
        errors.append("valid-time NWP contract must declare target_time join_keys")

    for path_key, hash_key in (("source_path", "source_sha256"), ("metadata_path", "metadata_sha256")):
        _check_contract_artifact_hash(
            contract,
            path_key=path_key,
            hash_key=hash_key,
            project_root=project_root,
            errors=errors,
        )

    row_count = 0
    invalid_target_rows = 0
    target_before_source_rows = 0
    source_range = contract.get("resampled_time_range", contract.get("target_time_range"))
    source_start = source_end = pd.NaT
    if isinstance(source_range, dict):
        source_start = pd.to_datetime(source_range.get("start"), errors="coerce")
        source_end = pd.to_datetime(source_range.get("end"), errors="coerce")
    if pd.isna(source_start) or pd.isna(source_end):
        errors.append("valid-time NWP contract lacks a valid resampled_time_range")
    elif source_start > source_end:
        errors.append("valid-time NWP resampled_time_range is inverted")

    usecols = ["target_time"] if "target_time" in header.columns else []
    if usecols:
        try:
            for chunk in pd.read_csv(dataset_path, usecols=usecols, chunksize=200_000):
                row_count += int(len(chunk))
                target = pd.to_datetime(chunk["target_time"], errors="coerce")
                invalid_target_rows += int(target.isna().sum())
                if not pd.isna(source_start) and not pd.isna(source_end):
                    target_before_source_rows += int(((target < source_start) | (target > source_end)).sum())
        except Exception as exc:
            errors.append(f"valid-time NWP feature rows cannot be validated: {exc}")
    if invalid_target_rows:
        errors.append(f"valid-time NWP invalid target_time rows={invalid_target_rows}")
    if target_before_source_rows:
        errors.append(f"valid-time NWP target_time outside source coverage rows={target_before_source_rows}")

    return {
        "ok": not errors,
        "required": True,
        "record_shape": "valid_time_series",
        "manifest_status": contract.get("status"),
        "rows": row_count,
        "invalid_target_time_rows": invalid_target_rows,
        "target_outside_source_coverage_rows": target_before_source_rows,
        "errors": list(dict.fromkeys(errors)),
    }


def _check_contract_artifact_hash(
    contract: dict[str, Any],
    *,
    path_key: str,
    hash_key: str,
    project_root: Path | None,
    errors: list[str],
) -> None:
    raw_path = contract.get(path_key)
    expected_hash = contract.get(hash_key)
    if not isinstance(raw_path, str) or not raw_path:
        errors.append(f"valid-time NWP contract lacks {path_key}")
        return
    if not isinstance(expected_hash, str) or len(expected_hash) != 64:
        errors.append(f"valid-time NWP contract lacks a valid {hash_key}")
        return
    root = project_root or Path.cwd()
    path = _resolve_path(raw_path, root)
    if not path.is_file():
        errors.append(f"valid-time NWP {path_key} does not exist: {path}")
        return
    if _sha256(path) != expected_hash:
        errors.append(f"valid-time NWP {hash_key} does not match current artifact")


def _issued_nwp_input_check(
    dataset_path: Path,
    *,
    header: pd.DataFrame,
    contract: dict[str, Any],
    errors: list[str],
) -> dict[str, Any]:
    """Retain strict checks for future issued-forecast-record inputs."""
    required_manifest_columns = {
        "issue_time",
        "target_time",
        "forecast_run_time",
        "lead_minutes",
        "model",
    }
    declared = contract.get("required_columns")
    if not isinstance(declared, list) or not required_manifest_columns.issubset(set(declared)):
        errors.append("issued-NWP contract is missing required forecast-record fields")

    dataset_columns = {
        "issue_time",
        "target_time",
        "nwp_forecast_run_time",
        "nwp_lead_minutes",
        "nwp_model",
    }
    missing_columns = sorted(dataset_columns - set(header.columns))
    if missing_columns:
        errors.append(f"long-horizon dataset lacks issued-NWP columns={missing_columns}")
        return {
            "ok": False,
            "required": True,
            "record_shape": "issued_forecast_records",
            "manifest_status": contract.get("status"),
            "errors": list(dict.fromkeys(errors)),
        }

    row_count = 0
    missing_key_rows = 0
    run_after_issue_rows = 0
    issue_after_target_rows = 0
    lead_mismatch_rows = 0
    invalid_time_rows = 0
    try:
        for chunk in pd.read_csv(dataset_path, usecols=sorted(dataset_columns), chunksize=200_000):
            row_count += int(len(chunk))
            issue = pd.to_datetime(chunk["issue_time"], errors="coerce")
            target = pd.to_datetime(chunk["target_time"], errors="coerce")
            run = pd.to_datetime(chunk["nwp_forecast_run_time"], errors="coerce")
            lead = pd.to_numeric(chunk["nwp_lead_minutes"], errors="coerce")
            model = chunk["nwp_model"].astype("string").str.strip()
            invalid_time = issue.isna() | target.isna() | run.isna() | lead.isna()
            invalid_time_rows += int(invalid_time.sum())
            missing_key_rows += int((model.isna() | model.eq("")).sum())
            valid_time = ~invalid_time
            run_after_issue_rows += int((valid_time & (run > issue)).sum())
            issue_after_target_rows += int((valid_time & (issue >= target)).sum())
            expected_lead = (target - run).dt.total_seconds() / 60.0
            valid_lead = valid_time & np.isfinite(lead.to_numpy(dtype=float))
            lead_mismatch_rows += int(
                (
                    valid_lead
                    & ~np.isclose(
                        lead.loc[valid_lead].to_numpy(dtype=float),
                        expected_lead.loc[valid_lead].to_numpy(dtype=float),
                        rtol=0.0,
                        atol=1e-6,
                    )
                ).sum()
            )
    except Exception as exc:
        errors.append(f"long-horizon NWP feature rows cannot be validated: {exc}")

    for label, count in (
        ("issued-NWP invalid time rows", invalid_time_rows),
        ("issued-NWP missing model rows", missing_key_rows),
        ("issued-NWP forecast_run_time after issue_time rows", run_after_issue_rows),
        ("issued-NWP issue_time not before target_time rows", issue_after_target_rows),
        ("issued-NWP lead_minutes mismatch rows", lead_mismatch_rows),
    ):
        if count:
            errors.append(f"{label}={count}")
    return {
        "ok": not errors,
        "required": True,
        "record_shape": "issued_forecast_records",
        "manifest_status": contract.get("status"),
        "rows": row_count,
        "invalid_time_rows": invalid_time_rows,
        "missing_model_rows": missing_key_rows,
        "forecast_run_after_issue_rows": run_after_issue_rows,
        "issue_not_before_target_rows": issue_after_target_rows,
        "lead_mismatch_rows": lead_mismatch_rows,
        "errors": list(dict.fromkeys(errors)),
    }


def _nwp_temporal_contract_check(
    dataset_path: Path,
    *,
    build_manifest_path: Path | None,
    scale: str,
) -> dict[str, Any]:
    """Compatibility alias for callers using the former check name."""
    return _nwp_input_contract_check(
        dataset_path,
        build_manifest_path=build_manifest_path,
        scale=scale,
    )


def _record_contract(
    records: pd.DataFrame,
    *,
    manifest: ModelManifest,
    expected_site: str,
    expected_scale: str,
    expected_run_id: str,
    manifest_sha256: str,
) -> dict[str, Any]:
    missing = sorted(_RECORD_COLUMNS - set(records.columns))
    if missing:
        return {"ok": False, "errors": [f"prediction records missing columns={missing}"]}
    if records.empty:
        return {"ok": False, "errors": ["prediction records are empty"]}

    errors: list[str] = []
    issue = pd.to_datetime(records["issue_time"], errors="coerce")
    target = pd.to_datetime(records["target_time"], errors="coerce")
    horizon = pd.to_numeric(records["horizon_min"], errors="coerce")
    horizon_values = horizon.to_numpy(float)
    invalid_horizon = ~np.isfinite(horizon_values) | (horizon_values <= 0) | (horizon_values != np.floor(horizon_values))
    invalid_time = issue.isna().to_numpy() | target.isna().to_numpy()
    valid = ~invalid_horizon & ~invalid_time
    elapsed = np.full(len(records), np.nan)
    elapsed[valid] = (target.loc[valid] - issue.loc[valid]).dt.total_seconds().to_numpy(float)
    invalid_clock = valid & ~np.isclose(elapsed, horizon_values * 60.0, rtol=0.0, atol=1e-6)
    keys = pd.DataFrame({"issue_time": issue, "target_time": target, "horizon_min": horizon})
    duplicate_rows = int(keys.duplicated(keep=False).sum())
    numeric = records.loc[:, ["target", *_PREDICTIONS]].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    finite = np.isfinite(numeric).all(axis=1)
    ordered = (numeric[:, 1] <= numeric[:, 2]) & (numeric[:, 2] <= numeric[:, 3])
    interval_rows = int((finite & ~ordered).sum())
    for label, count in (
        ("invalid time rows", int(invalid_time.sum())),
        ("invalid horizon rows", int(invalid_horizon.sum())),
        ("time contract failure rows", int(invalid_clock.sum())),
        ("duplicate key rows", duplicate_rows),
        ("non-finite numeric rows", int((~finite).sum())),
        ("interval order failure rows", interval_rows),
    ):
        if count:
            errors.append(f"{label}={count}")
    expected = {
        "site": expected_site,
        "scale": expected_scale,
        "run_id": expected_run_id,
        "timezone": manifest.timezone,
        "split": "test",
        "dataset_sha256": manifest.dataset_sha256,
        "dataset_manifest_sha256": manifest.dataset_manifest_sha256,
        "model_manifest_sha256": manifest_sha256,
    }
    for field, value in expected.items():
        mismatches = int((records[field].isna() | (records[field].astype(str) != str(value))).sum())
        if mismatches:
            errors.append(f"prediction record {field} mismatch rows={mismatches}")
    allowed = set(_horizons(manifest.horizon_minutes))
    observed = set(horizon.loc[~invalid_horizon].astype(int))
    if not observed.issubset(allowed):
        errors.append("prediction records contain unsupported horizons")
    return {
        "ok": not errors,
        "errors": errors,
        "rows": int(len(records)),
        "duplicate_key_rows": duplicate_rows,
        "interval_order_failure_rows": interval_rows,
    }


def _parity_check(
    records: pd.DataFrame,
    *,
    manifest: ModelManifest,
    model_dir: Path,
    dataset_path: Path,
    site: str,
    scale: str,
    tolerance_kw: float,
) -> dict[str, Any]:
    offline = _complete_window(records, manifest)
    if offline is not None:
        input_frame, error = _input_window(dataset_path, offline["issue_time"].iloc[0], "test", manifest)
        if error:
            return {"status": "failed", "accepted": False, "reason": error}
        assert input_frame is not None
        if not _key_frame(input_frame).equals(_key_frame(offline)):
            return {"status": "failed", "accepted": False, "reason": "dataset and saved-record keys differ"}
        online, error = _online_prediction(input_frame, manifest, model_dir)
        if error:
            return {"status": "failed", "accepted": False, "reason": error}
        return _compare(online, offline, mode="test_saved_offline", split="test", tolerance_kw=tolerance_kw)

    if (site, scale) != ("hangyan", "medium_term"):
        return {
            "status": "failed",
            "accepted": False,
            "reason": "no complete test issue window exists in saved records",
        }
    issue_time = _find_complete_issue(dataset_path, "validation", manifest)
    if issue_time is None:
        return {
            "status": "not_applicable",
            "accepted": False,
            "reason": "no complete validation issue window exists for technical parity",
        }
    input_frame, error = _input_window(dataset_path, issue_time, "validation", manifest)
    if error:
        return {"status": "not_applicable", "accepted": False, "reason": error}
    assert input_frame is not None
    online, error = _online_prediction(input_frame, manifest, model_dir)
    if error:
        return {"status": "failed", "accepted": False, "reason": error}
    try:
        offline = _independent_medium_replay(input_frame, manifest, model_dir)
    except Exception as exc:
        return {"status": "not_applicable", "accepted": False, "reason": f"independent replay unavailable: {exc}"}
    return _compare(
        online,
        offline,
        mode="validation_independent_model_replay",
        split="validation",
        tolerance_kw=tolerance_kw,
        success_status="validation_parity_only",
    )


def _online_prediction(
    frame: pd.DataFrame,
    manifest: ModelManifest,
    model_dir: Path,
) -> tuple[pd.DataFrame | None, str | None]:
    columns = ["issue_time", "target_time", "horizon_min", *manifest.required_feature_columns]
    try:
        response = run_online_inference(
            OnlineInferenceRequest(
                request_id="candidate-verification",
                plant_id=manifest.plant_id,
                task=OnlineInferenceTask(
                    forecast_scale=manifest.scale_name,
                    prediction_length=int(manifest.prediction_length),
                    freq=manifest.freq,
                ),
                history_features=frame.loc[:, list(dict.fromkeys(columns))].to_dict(orient="records"),
            ),
            model_path=model_dir,
        )
        return pd.DataFrame(response.forecast), None
    except Exception as exc:
        return None, f"online inference failed: {exc}"


def _independent_medium_replay(
    frame: pd.DataFrame,
    manifest: ModelManifest,
    model_dir: Path,
) -> pd.DataFrame:
    """Direct model replay for the current Hangyan medium-term single-model package."""
    if manifest.architecture != "single_model":
        raise ValueError(f"expected single_model, got {manifest.architecture}")
    working = frame.copy()
    for column in manifest.required_feature_columns:
        working[column] = pd.to_numeric(working[column], errors="raise").astype("float32")
    predictions: dict[str, np.ndarray] = {}
    for head in _HEADS:
        group = joblib.load(model_dir / manifest.model_files[head])
        if not isinstance(group, PVGroupModel):
            raise TypeError(f"unsupported model head type for {head}")
        raw = group.model.predict(working[group.features])
        if group.target_type == "residual":
            csi = working["csi_issue"].to_numpy(float) + raw
        elif group.target_type == "direct_csi":
            csi = raw
        else:
            raise ValueError(f"unsupported target_type={group.target_type}")
        predictions[head] = np.clip(
            np.clip(csi, 0.0, manifest.pred_csi_clip_max) * working["p_clear_target"].to_numpy(float),
            0.0,
            manifest.capacity_kw,
        )
    point = predictions["point"]
    lower = np.minimum(np.minimum(predictions["p10"], point), predictions["p90"])
    upper = np.maximum(np.maximum(predictions["p10"], point), predictions["p90"])
    output = working.loc[:, ["issue_time", "target_time", "horizon_min"]].copy()
    output["pred_p10"], output["pred_power"], output["pred_p90"] = lower, point, upper
    return output


def _compare(
    online: pd.DataFrame | None,
    offline: pd.DataFrame,
    *,
    mode: str,
    split: str,
    tolerance_kw: float,
    success_status: str = "passed",
) -> dict[str, Any]:
    if online is None:
        return {"status": "failed", "accepted": False, "reason": "online prediction is empty"}
    try:
        online_keys, offline_keys = _prediction_frame(online), _prediction_frame(offline)
    except Exception as exc:
        return {"status": "failed", "accepted": False, "reason": f"prediction frame invalid: {exc}"}
    keys = ["issue_time", "target_time", "horizon_min"]
    merged = offline_keys.merge(online_keys, on=keys, suffixes=("_offline", "_online"), how="outer", indicator=True)
    if len(merged) != len(offline_keys) or not (merged["_merge"] == "both").all():
        return {"status": "failed", "accepted": False, "reason": "online and offline keys differ"}
    differences = {
        column: float(np.abs(merged[f"{column}_online"] - merged[f"{column}_offline"]).max())
        for column in _PREDICTIONS
    }
    if not all(np.isfinite(value) for value in differences.values()):
        return {"status": "failed", "accepted": False, "reason": "online prediction contains non-finite values"}
    passed = all(np.isfinite(value) and value <= tolerance_kw for value in differences.values())
    return {
        "status": success_status if passed else "failed",
        "accepted": passed,
        "mode": mode,
        "source_split": split,
        "issue_time": offline_keys["issue_time"].iloc[0].isoformat(),
        "rows": int(len(merged)),
        "tolerance_kw": float(tolerance_kw),
        "max_abs_difference_kw": differences,
    }


def _complete_window(records: pd.DataFrame, manifest: ModelManifest) -> pd.DataFrame | None:
    frame = records.copy()
    frame["issue_time"] = pd.to_datetime(frame["issue_time"], errors="raise")
    frame["target_time"] = pd.to_datetime(frame["target_time"], errors="raise")
    frame["horizon_min"] = pd.to_numeric(frame["horizon_min"], errors="raise").astype(int)
    expected_horizons = set(_horizons(manifest.horizon_minutes))
    for _, group in frame.groupby("issue_time", sort=True):
        if len(group) == manifest.prediction_length and set(group["horizon_min"]) == expected_horizons:
            return group.sort_values(["target_time", "horizon_min"]).reset_index(drop=True)
    return None


def _find_complete_issue(dataset_path: Path, split: str, manifest: ModelManifest) -> pd.Timestamp | None:
    counts: dict[str, int] = {}
    horizons: dict[str, set[int]] = {}
    try:
        for chunk in pd.read_csv(dataset_path, usecols=["split", "issue_time", "horizon_min"], chunksize=200_000):
            for row in chunk.loc[chunk["split"].astype(str) == split].itertuples(index=False):
                key = str(row.issue_time)
                counts[key] = counts.get(key, 0) + 1
                horizons.setdefault(key, set()).add(int(row.horizon_min))
    except Exception:
        return None
    expected_horizons = set(_horizons(manifest.horizon_minutes))
    for key in sorted(counts):
        if counts[key] == manifest.prediction_length and horizons[key] == expected_horizons:
            return pd.Timestamp(key)
    return None


def _input_window(
    dataset_path: Path,
    issue_time: pd.Timestamp,
    split: str,
    manifest: ModelManifest,
) -> tuple[pd.DataFrame | None, str | None]:
    columns = list(dict.fromkeys(["split", "issue_time", "target_time", "horizon_min", *manifest.required_feature_columns]))
    parts: list[pd.DataFrame] = []
    try:
        for chunk in pd.read_csv(dataset_path, usecols=columns, chunksize=200_000):
            parsed = pd.to_datetime(chunk["issue_time"], errors="coerce")
            match = (parsed == issue_time) & (chunk["split"].astype(str) == split)
            if match.any():
                parts.append(chunk.loc[match])
    except Exception as exc:
        return None, f"cannot read dataset input window: {exc}"
    frame = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=columns)
    if len(frame) != manifest.prediction_length:
        return None, f"dataset {split} issue window rows={len(frame)}, expected={manifest.prediction_length}"
    try:
        frame["issue_time"] = pd.to_datetime(frame["issue_time"], errors="raise")
        frame["target_time"] = pd.to_datetime(frame["target_time"], errors="raise")
        frame["horizon_min"] = pd.to_numeric(frame["horizon_min"], errors="raise").astype(int)
    except Exception as exc:
        return None, f"dataset input window has invalid time fields: {exc}"
    if set(frame["horizon_min"]) != set(_horizons(manifest.horizon_minutes)):
        return None, "dataset input window does not match manifest horizons"
    if frame[["issue_time", "target_time", "horizon_min"]].duplicated().any():
        return None, "dataset input window contains duplicate prediction keys"
    return frame.sort_values(["target_time", "horizon_min"]).reset_index(drop=True), None


def _prediction_frame(frame: pd.DataFrame) -> pd.DataFrame:
    columns = ["issue_time", "target_time", "horizon_min", *_PREDICTIONS]
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"missing columns={missing}")
    result = frame.loc[:, columns].copy()
    result["issue_time"] = pd.to_datetime(result["issue_time"], errors="raise")
    result["target_time"] = pd.to_datetime(result["target_time"], errors="raise")
    result["horizon_min"] = pd.to_numeric(result["horizon_min"], errors="raise").astype(int)
    for column in _PREDICTIONS:
        result[column] = pd.to_numeric(result[column], errors="raise").astype(float)
    return result.sort_values(["issue_time", "target_time", "horizon_min"]).reset_index(drop=True)


def _key_frame(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.loc[:, ["issue_time", "target_time", "horizon_min"]].copy()
    result["issue_time"] = pd.to_datetime(result["issue_time"], errors="raise")
    result["target_time"] = pd.to_datetime(result["target_time"], errors="raise")
    result["horizon_min"] = pd.to_numeric(result["horizon_min"], errors="raise").astype(int)
    return result.sort_values(["issue_time", "target_time", "horizon_min"]).reset_index(drop=True)


def _package_pairs(run_root: Path) -> set[tuple[str, str]]:
    root = run_root / "lightgbm"
    if not root.is_dir():
        return set()
    return {
        (site_dir.name, scale_dir.name)
        for scale_dir in root.iterdir() if scale_dir.is_dir()
        for site_dir in scale_dir.iterdir() if site_dir.is_dir()
    }


def _pair_list(values: set[tuple[str, str]]) -> list[dict[str, str]]:
    return [{"site": site, "scale": scale} for site, scale in sorted(values)]


def _build_manifest_path(dataset_path: Path, *, site: str, scale: str, project_root: Path) -> Path | None:
    candidates = [project_root / "outputs" / "dataset_build" / site / scale / "manifest.json"]
    if len(dataset_path.parents) > 3:
        candidates.append(dataset_path.parents[3] / "outputs" / "dataset_build" / site / scale / "manifest.json")
    return next((path for path in candidates if path.is_file()), None)


def _resolve_path(value: str, project_root: Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else project_root / path


def _horizons(values: Any) -> list[int]:
    if not isinstance(values, (list, tuple)):
        return []
    result: list[int] = []
    for value in values:
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return []
        if not np.isfinite(numeric) or numeric <= 0 or numeric != np.floor(numeric):
            return []
        result.append(int(numeric))
    return result if result and len(result) == len(set(result)) and min(result) > 0 else []


def _sha256(path: Path | None) -> str:
    if path is None:
        return ""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _not_run() -> dict[str, Any]:
    return {"status": "not_run", "accepted": False, "reason": "parity prerequisites did not pass"}
