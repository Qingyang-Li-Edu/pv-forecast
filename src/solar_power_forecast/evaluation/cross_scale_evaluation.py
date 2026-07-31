"""Comparable metrics on the strict five-scale test-time intersection."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from solar_power_forecast.evaluation.metrics import east_china_lambda, rmse
from solar_power_forecast.inference.model_package_manifest import load_model_manifest


COMMON_TEST_SCALES = (
    "single_point",
    "ultra_short",
    "day_ahead",
    "short_term",
    "medium_term",
)

_REQUIRED_COLUMNS = {
    "issue_time",
    "target_time",
    "target",
    "pred_power",
    "pred_p10",
    "pred_p90",
    "is_generation_time",
}
_NUMERIC_COLUMNS = ("target", "pred_power", "pred_p10", "pred_p90")
_INTERVAL_NOMINAL_COVERAGE = 0.8
_TARGET_TOLERANCE_KW = 1e-6

RecordSource = pd.DataFrame | str | Path


def resolve_candidate_common_test_inputs(
    *,
    run_id: str,
    site: str,
    output_root: str | Path = "outputs",
) -> tuple[dict[str, Path], float]:
    """Locate and validate the five completed candidate packages for one site."""
    if not run_id.strip() or not site.strip():
        raise ValueError("Candidate common-test evaluation requires non-empty run_id and site")

    root = Path(output_root)
    records_by_scale: dict[str, Path] = {}
    capacities: list[float] = []
    timezones: set[str] = set()
    for scale in COMMON_TEST_SCALES:
        package_dir = root / "candidates" / run_id / "lightgbm" / scale / site
        model_dir = package_dir / "model"
        artifacts_dir = package_dir / "artifacts"
        required_paths = (
            model_dir / "model_manifest.json",
            package_dir / "logs" / "train.log",
            artifacts_dir / "training_summary.json",
            artifacts_dir / "feature_importance.csv",
            artifacts_dir / "prediction_records.csv",
            artifacts_dir / "prediction_records.parquet",
            artifacts_dir / "metrics.json",
        )
        missing_paths = [path for path in required_paths if not path.is_file()]
        if missing_paths:
            missing = ", ".join(str(path) for path in missing_paths)
            raise FileNotFoundError(f"Candidate package is incomplete for {site}/{scale}: {missing}")

        manifest = load_model_manifest(model_dir)
        if manifest.run_id != run_id:
            raise ValueError(
                f"Candidate manifest run_id mismatch for {site}/{scale}: {manifest.run_id}"
            )
        if manifest.site_name != site:
            raise ValueError(
                f"Candidate manifest site mismatch for {site}/{scale}: {manifest.site_name}"
            )
        if manifest.scale_name != scale:
            raise ValueError(
                f"Candidate manifest scale mismatch for {site}/{scale}: {manifest.scale_name}"
            )
        try:
            capacity_kw = float(manifest.capacity_kw)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Candidate manifest capacity_kw is invalid for {site}/{scale}"
            ) from error
        if not np.isfinite(capacity_kw) or capacity_kw <= 0:
            raise ValueError(
                f"Candidate manifest capacity_kw must be positive for {site}/{scale}"
            )
        capacities.append(capacity_kw)
        if not manifest.timezone:
            raise ValueError(f"Candidate manifest timezone is empty for {site}/{scale}")
        timezones.add(manifest.timezone)

        model_files = {**manifest.model_files, **manifest.scaler_files}
        missing_model_files = [
            model_dir / filename
            for filename in model_files.values()
            if not (model_dir / filename).is_file()
        ]
        if missing_model_files:
            missing = ", ".join(str(path) for path in missing_model_files)
            raise FileNotFoundError(
                f"Candidate manifest references missing files for {site}/{scale}: {missing}"
            )
        records_by_scale[scale] = artifacts_dir / "prediction_records.parquet"

    if not np.allclose(capacities, capacities[0], rtol=0.0, atol=1e-9):
        raise ValueError(f"Candidate manifests use inconsistent capacity_kw values for {site}")
    if len(timezones) != 1:
        raise ValueError(f"Candidate manifests use inconsistent timezones for {site}: {sorted(timezones)}")
    return records_by_scale, capacities[0]


def evaluate_common_test_set(
    records_by_scale: Mapping[str, RecordSource],
    *,
    capacity_kw: float,
) -> dict[str, Any]:
    """Evaluate latest predictions on the strict local-time five-scale intersection."""
    if not np.isfinite(capacity_kw) or capacity_kw <= 0:
        raise ValueError("Common-test evaluation requires capacity_kw > 0")
    if set(records_by_scale) != set(COMMON_TEST_SCALES):
        raise ValueError(
            "Common-test evaluation requires exactly the five forecast scales: "
            f"{list(COMMON_TEST_SCALES)}"
        )

    latest_by_scale: dict[str, pd.DataFrame] = {}
    sites: set[str] = set()
    for scale in COMMON_TEST_SCALES:
        frame = _load_records(records_by_scale[scale], scale=scale)
        if "site" in frame:
            sites.update(frame["site"].dropna().astype(str).unique())
        latest_by_scale[scale] = _latest_by_local_target_time(frame)
    if len(sites) > 1:
        raise ValueError(f"Common-test records contain multiple sites: {sorted(sites)}")

    common_times = set(latest_by_scale[COMMON_TEST_SCALES[0]]["target_time_local"])
    for scale in COMMON_TEST_SCALES[1:]:
        common_times.intersection_update(latest_by_scale[scale]["target_time_local"])
    if not common_times:
        raise ValueError("Common-test evaluation found no common target_time across five scales")

    ordered_times = pd.Index(sorted(common_times), name="target_time_local")
    common_by_scale = {
        scale: frame.set_index("target_time_local").loc[ordered_times].reset_index()
        for scale, frame in latest_by_scale.items()
    }
    generation_mask = _validate_common_facts(common_by_scale)
    if not generation_mask.any():
        raise ValueError("Common-test intersection contains no generation-time target rows")

    metrics = [
        _metric_row(scale, frame.loc[generation_mask], capacity_kw=capacity_kw)
        for scale, frame in common_by_scale.items()
    ]
    return {
        "site": next(iter(sites), ""),
        "selection": "latest_issue_per_target_time",
        "common_target_times": int(len(ordered_times)),
        "generation_target_times": int(generation_mask.sum()),
        "pv_interpolation": {
            "target_contains_linear_interpolation": bool(
                common_by_scale[COMMON_TEST_SCALES[0]]["is_interpolated_target"].any()
            ),
            "interpolated_target_times": int(
                common_by_scale[COMMON_TEST_SCALES[0]]["is_interpolated_target"].sum()
            ),
            "observed_target_times": int(
                (~common_by_scale[COMMON_TEST_SCALES[0]]["is_interpolated_target"]).sum()
            ),
            "formal_target_population": "observed_only",
            "all_target_metrics_role": "coverage_diagnostic",
        },
        "metrics": metrics,
    }


def write_common_test_evaluation(
    records_by_scale: Mapping[str, RecordSource],
    *,
    run_id: str,
    site: str,
    capacity_kw: float,
    output_root: str | Path = "outputs",
) -> dict[str, Path]:
    """Write common-test CSV and JSON under one candidate evaluation directory."""
    if not run_id.strip() or not site.strip():
        raise ValueError("Common-test output requires non-empty run_id and site")

    result = evaluate_common_test_set(records_by_scale, capacity_kw=capacity_kw)
    if result["site"] and result["site"] != site:
        raise ValueError(
            f"Common-test output site={site} does not match records site={result['site']}"
        )
    payload = {**result, "run_id": run_id, "site": site}

    output_dir = Path(output_root) / "candidates" / run_id / "evaluation" / site
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "common_test_metrics.csv"
    json_path = output_dir / "common_test_metrics.json"
    pd.DataFrame(payload["metrics"]).to_csv(csv_path, index=False)
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return {"csv": csv_path, "json": json_path}


def _load_records(source: RecordSource, *, scale: str) -> pd.DataFrame:
    if isinstance(source, pd.DataFrame):
        frame = source.copy()
    elif isinstance(source, (str, Path)):
        path = Path(source)
        if path.suffix.lower() not in {".parquet", ".pq"}:
            raise ValueError(f"Common-test input for {scale} must be a Parquet file: {path}")
        frame = pd.read_parquet(path)
    else:
        raise TypeError(f"Unsupported common-test input for {scale}: {type(source).__name__}")

    missing = sorted(_REQUIRED_COLUMNS - set(frame.columns))
    if missing:
        raise KeyError(f"Common-test records for {scale} are missing columns: {missing}")
    if frame.empty:
        raise ValueError(f"Common-test records for {scale} are empty")
    if "scale" in frame and set(frame["scale"].dropna().astype(str).unique()) != {scale}:
        raise ValueError(f"Common-test records do not match mapping scale={scale}")
    return frame


def _latest_by_local_target_time(frame: pd.DataFrame) -> pd.DataFrame:
    prepared = frame.copy()
    timezone_name = _single_timezone(prepared)
    prepared["target_time_local"] = _local_wall_times(
        prepared["target_time"], timezone_name=timezone_name
    )
    prepared["issue_time_local"] = _local_wall_times(
        prepared["issue_time"], timezone_name=timezone_name
    )
    prepared = prepared.sort_values(["target_time_local", "issue_time_local"])
    latest = prepared.groupby("target_time_local", sort=True, as_index=False).tail(1).copy()

    for column in _NUMERIC_COLUMNS:
        latest[column] = pd.to_numeric(latest[column], errors="raise").astype("float64")
    if not np.isfinite(latest.loc[:, _NUMERIC_COLUMNS].to_numpy()).all():
        raise ValueError("Common-test records contain non-finite metric values")
    if not latest["is_generation_time"].map(
        lambda value: isinstance(value, (bool, np.bool_))
    ).all():
        raise ValueError("Common-test records require boolean generation flags")
    latest["is_generation_time"] = latest["is_generation_time"].astype(bool)
    if "is_interpolated_target" not in latest.columns:
        latest["is_interpolated_target"] = False
    else:
        interpolated = pd.to_numeric(latest["is_interpolated_target"], errors="coerce")
        if interpolated.isna().any() or ~interpolated.isin([0, 1]).all():
            raise ValueError("Common-test provenance flag is_interpolated_target must be binary")
        latest["is_interpolated_target"] = interpolated.astype(bool)
    if (
        (latest["pred_p10"] > latest["pred_power"])
        | (latest["pred_power"] > latest["pred_p90"])
    ).any():
        raise ValueError("Common-test records contain unordered prediction intervals")
    return latest.reset_index(drop=True)


def _single_timezone(frame: pd.DataFrame) -> str | None:
    if "timezone" not in frame:
        return None
    values = frame["timezone"].dropna().astype(str).unique()
    if len(values) > 1:
        raise ValueError("Common-test records contain multiple timezones within one scale")
    return str(values[0]) if len(values) else None


def _local_wall_times(values: pd.Series, *, timezone_name: str | None) -> pd.Series:
    parsed = pd.to_datetime(values, errors="raise")
    if isinstance(parsed.dtype, pd.DatetimeTZDtype):
        if timezone_name:
            parsed = parsed.dt.tz_convert(timezone_name)
        return parsed.dt.tz_localize(None)
    return parsed


def _validate_common_facts(common_by_scale: Mapping[str, pd.DataFrame]) -> np.ndarray:
    reference = common_by_scale[COMMON_TEST_SCALES[0]]
    target = reference["target"].to_numpy(dtype=np.float64)
    generation = reference["is_generation_time"].to_numpy(dtype=bool)
    for scale in COMMON_TEST_SCALES[1:]:
        current = common_by_scale[scale]
        if not np.allclose(
            current["target"].to_numpy(dtype=np.float64),
            target,
            rtol=0.0,
            atol=_TARGET_TOLERANCE_KW,
        ):
            raise ValueError(f"target values are inconsistent across scales at scale={scale}")
        if not np.array_equal(
            current["is_generation_time"].to_numpy(dtype=bool), generation
        ):
            raise ValueError(f"generation flags are inconsistent across scales at scale={scale}")
        if not np.array_equal(
            current["is_interpolated_target"].to_numpy(dtype=bool),
            reference["is_interpolated_target"].to_numpy(dtype=bool),
        ):
            raise ValueError(f"target provenance is inconsistent across scales at scale={scale}")
    return generation


def _metric_row(scale: str, frame: pd.DataFrame, *, capacity_kw: float) -> dict[str, Any]:
    target = frame["target"].to_numpy(dtype=np.float64)
    prediction = frame["pred_power"].to_numpy(dtype=np.float64)
    lower = frame["pred_p10"].to_numpy(dtype=np.float64)
    upper = frame["pred_p90"].to_numpy(dtype=np.float64)
    observed = frame.loc[~frame["is_interpolated_target"]]
    observed_target = observed["target"].to_numpy(dtype=np.float64)
    observed_prediction = observed["pred_power"].to_numpy(dtype=np.float64)
    return {
        "scale": scale,
        "n_rows": int(len(frame)),
        "rmse_kw": rmse(target, prediction),
        "accuracy_pct": east_china_lambda(target, prediction, capacity_kw=capacity_kw),
        "interval_nominal_coverage": _INTERVAL_NOMINAL_COVERAGE,
        "interval_coverage": float(np.mean((target >= lower) & (target <= upper))),
        "mean_interval_width_kw": float(np.mean(upper - lower)),
        "observed_target_rows": int(len(observed)),
        "interpolated_target_rows": int(frame["is_interpolated_target"].sum()),
        "observed_target_rmse_kw": rmse(observed_target, observed_prediction),
        "observed_target_accuracy_pct": east_china_lambda(
            observed_target,
            observed_prediction,
            capacity_kw=capacity_kw,
        ),
    }
