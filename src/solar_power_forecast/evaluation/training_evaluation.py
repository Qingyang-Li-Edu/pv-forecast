"""Training-stage forecast records and evaluation selections.

This module is intentionally independent from model fitting.  It receives a
complete test prediction record, validates the time contract once, then emits
the two project evaluation views required by later reports.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd

from solar_power_forecast.evaluation.metrics import east_china_lambda, rmse
from solar_power_forecast.evaluation.regional_formulas import RegionalFormula, get_formula


_PREDICTION_COLUMNS = frozenset(
    {
        "issue_time",
        "target_time",
        "horizon_min",
        "target",
        "pred_power",
        "pred_p10",
        "pred_p90",
        "is_generation_time",
    }
)
_REQUIRED_COLUMNS = _PREDICTION_COLUMNS | {"target_date_local"}
_EAST_CHINA_ISSUE_HOURS_LOCAL = (8, 20)
_ULTRA_SHORT_HORIZONS_MIN = tuple(range(15, 241, 15))
_LONG_HORIZON_STEP_MIN = 15
_P10_P90_NOMINAL_COVERAGE = 0.8


def normalise_prediction_records(
    frame: pd.DataFrame,
    *,
    site: str,
    scale: str,
    run_id: str,
    timezone: str,
    capacity_kw: float,
    dataset_sha256: str = "",
    dataset_manifest_sha256: str = "",
    model_manifest_sha256: str = "",
    interval_method: str = "lightgbm_quantile",
) -> pd.DataFrame:
    """Build the compact, traceable prediction record used for evaluation."""
    missing = sorted(_PREDICTION_COLUMNS - set(frame.columns))
    if missing:
        raise KeyError(f"Prediction records missing required columns: {missing}")
    if not run_id:
        raise ValueError("Prediction records require a non-empty run_id")
    if capacity_kw <= 0:
        raise ValueError("Prediction records require capacity_kw > 0")

    out = pd.DataFrame(index=frame.index)
    out["site"] = site
    out["scale"] = scale
    out["run_id"] = run_id
    out["timezone"] = timezone
    out["issue_time"] = pd.to_datetime(frame["issue_time"], errors="raise")
    out["target_time"] = pd.to_datetime(frame["target_time"], errors="raise")
    horizon_min = pd.to_numeric(frame["horizon_min"], errors="coerce").astype("float64")
    invalid_horizon = (
        ~np.isfinite(horizon_min.to_numpy(dtype=np.float64))
        | (horizon_min.to_numpy(dtype=np.float64) <= 0)
        | (horizon_min.to_numpy(dtype=np.float64) % 1 != 0)
    )
    invalid_horizon_count = int(invalid_horizon.sum())
    if invalid_horizon_count:
        raise ValueError(
            f"Prediction record structural contract failed: invalid horizon_min rows={invalid_horizon_count}"
        )
    out["horizon_min"] = horizon_min.astype("int64")
    out["target"] = pd.to_numeric(frame["target"], errors="coerce").astype("float64")
    out["pred_power"] = pd.to_numeric(frame["pred_power"], errors="coerce").astype("float64")
    out["is_generation_time"] = _parse_generation_time_flags(frame["is_generation_time"])
    out["split"] = frame["split"].astype("string") if "split" in frame.columns else "test"
    route = frame.get("single_point_route", frame.get("model_group", "lightgbm"))
    out["model_route"] = pd.Series(route, index=frame.index, dtype="string").fillna("lightgbm")

    out["pred_p10"] = pd.to_numeric(frame["pred_p10"], errors="coerce").astype("float64")
    out["pred_p90"] = pd.to_numeric(frame["pred_p90"], errors="coerce").astype("float64")
    out["is_interpolated_issue"] = _optional_binary_flag(
        frame,
        "is_interpolated_issue",
    )
    out["is_interpolated_target"] = _optional_binary_flag(
        frame,
        "is_interpolated_target",
    )
    out["pn_kw"] = float(capacity_kw)
    out["dataset_sha256"] = dataset_sha256
    out["dataset_manifest_sha256"] = dataset_manifest_sha256
    out["model_manifest_sha256"] = model_manifest_sha256
    out["interval_method"] = interval_method
    local_issue_time = _local_wall_times(out["issue_time"], timezone=timezone)
    local_target_time = _local_wall_times(out["target_time"], timezone=timezone)
    out["issue_slot"] = local_issue_time.dt.strftime("%H:%M")
    out["target_date_local"] = local_target_time.dt.strftime("%Y-%m-%d")

    elapsed_seconds = (out["target_time"] - out["issue_time"]).dt.total_seconds().to_numpy(dtype=np.float64)
    expected_seconds = out["horizon_min"].to_numpy(dtype=np.float64) * 60.0
    invalid_time_contract = ~np.isclose(
        elapsed_seconds,
        expected_seconds,
        rtol=0.0,
        atol=1e-6,
    )
    invalid_time_count = int(invalid_time_contract.sum())
    if invalid_time_count:
        raise ValueError(
            "Prediction record time contract failed "
            f"rows={invalid_time_count}: target_time must equal issue_time + horizon_min"
        )

    key_columns = ["issue_time", "target_time", "horizon_min"]
    duplicate_rows = out.duplicated(key_columns, keep=False)
    duplicate_count = int(duplicate_rows.sum())
    if duplicate_count:
        raise ValueError(
            "Prediction records contain duplicate issue_time, target_time, horizon_min keys "
            f"rows={duplicate_count}"
        )

    invalid_by_reason: dict[str, pd.Series] = {}
    for column in ("target", "pred_power", "pred_p10", "pred_p90"):
        invalid_by_reason[column] = pd.Series(
            ~np.isfinite(out[column].to_numpy(dtype=np.float64)),
            index=out.index,
        )
    invalid_by_reason["is_generation_time"] = out["is_generation_time"].isna()
    finite_interval = ~(
        invalid_by_reason["pred_power"]
        | invalid_by_reason["pred_p10"]
        | invalid_by_reason["pred_p90"]
    )
    invalid_by_reason["interval_order"] = finite_interval & ~(
        (out["pred_p10"] <= out["pred_power"])
        & (out["pred_power"] <= out["pred_p90"])
    )

    rejected = pd.Series(False, index=out.index)
    by_reason: dict[str, int] = {}
    for reason, mask in invalid_by_reason.items():
        count = int(mask.sum())
        if count:
            by_reason[reason] = count
            rejected |= mask

    accepted = out.loc[~rejected].copy()
    accepted["is_generation_time"] = accepted["is_generation_time"].astype("bool")
    accepted = accepted.sort_values(["target_time", "issue_time", "horizon_min"]).reset_index(drop=True)
    accepted.attrs["rejection_report"] = {
        "input_rows": int(len(out)),
        "accepted_rows": int(len(accepted)),
        "rejected_rows": int(rejected.sum()),
        "by_reason": by_reason,
    }
    return accepted


def evaluate_training_records(
    records: pd.DataFrame,
    *,
    scale: str,
    capacity_kw: float,
    region: str = "east_china",
    rule_version: str = "v1",
    issue_hours_local: Iterable[int] | None = None,
    expected_target_dates: Iterable[str | pd.Timestamp] | None = None,
) -> dict[str, Any]:
    """Return the training-stage metrics needed by later report generation."""
    _require_record_columns(records)
    target_is_interpolated = _optional_binary_flag(records, "is_interpolated_target")
    observed = records.loc[~target_is_interpolated].copy()
    interpolated_target_rows = int(target_is_interpolated.sum())
    return {
        "rejections": _rejection_report(records),
        "raw_generation_time": _metric_summary(records, capacity_kw=capacity_kw),
        "east_china_rule": evaluate_region_rule(
            records,
            scale=scale,
            capacity_kw=capacity_kw,
            region=region,
            rule_version=rule_version,
            issue_hours_local=issue_hours_local,
            expected_target_dates=expected_target_dates,
        ),
        "latest_available": evaluate_latest_issue(records, capacity_kw=capacity_kw),
        "horizon_curve": evaluate_horizon_curve(records, capacity_kw=capacity_kw),
        "pv_interpolation": {
            "target_contains_linear_interpolation": bool(interpolated_target_rows),
            "prediction_rows": int(len(records)),
            "observed_target_rows": int(len(observed)),
            "interpolated_target_rows": interpolated_target_rows,
            "formal_target_population": "observed_only",
            "all_target_metrics_role": "coverage_diagnostic",
            "observed_target_generation_time": _metric_summary(
                observed,
                capacity_kw=capacity_kw,
            ),
            "observed_target_east_china_rule": evaluate_region_rule(
                observed,
                scale=scale,
                capacity_kw=capacity_kw,
                region=region,
                rule_version=rule_version,
                issue_hours_local=issue_hours_local,
                expected_target_dates=expected_target_dates,
            ),
            "all_target_metrics_include_interpolated_targets": bool(interpolated_target_rows),
        },
    }


def evaluate_latest_issue(
    records: pd.DataFrame,
    *,
    capacity_kw: float,
    formula: RegionalFormula | None = None,
) -> dict[str, Any]:
    """Score the most recent available issue for every target timestamp."""
    _require_record_columns(records)
    selected = (
        records.sort_values(["target_time", "issue_time", "horizon_min"])
        .groupby("target_time", sort=True, as_index=False)
        .tail(1)
        .sort_values("target_time")
        .reset_index(drop=True)
    )
    return {
        "selection": "latest_available",
        "summary": _metric_summary(selected, capacity_kw=capacity_kw, formula=formula),
        "daily": _daily_metrics(selected, capacity_kw=capacity_kw, formula=formula),
    }


def _evaluate_with_formula(
    records: pd.DataFrame,
    *,
    formula: RegionalFormula,
    scale: str,
    capacity_kw: float,
    issue_hours_local: Iterable[int] | None = None,
    expected_target_dates: Iterable[str | pd.Timestamp] | None = None,
) -> dict[str, Any]:
    """Apply a regional formula to one prediction scale."""
    rule_tag = f"{formula.region}/{formula.version}"
    _require_record_columns(records)
    if scale == "ultra_short":
        selected, coverage = _mean_predictions_by_target_time(
            records,
            expected_horizons_min=_ULTRA_SHORT_HORIZONS_MIN,
        )
        summary = _metric_summary(selected, capacity_kw=capacity_kw, formula=formula)
        summary["n_target_times"] = int(len(selected))
        return {
            "rule": rule_tag,
            "status": (
                "applicable"
                if coverage["complete_target_times"]
                else "insufficient_coverage"
            ),
            "selection": "target_time_16_prediction_mean",
            "summary": summary,
            "coverage": coverage,
            "daily": _daily_metrics(selected, capacity_kw=capacity_kw, formula=formula),
        }
    if scale == "short_term":
        issue_hours = _normalise_issue_hours_local(issue_hours_local)
        return _windowed_target_time_mean(
            records,
            formula=formula,
            capacity_kw=capacity_kw,
            days_back=3,
            issue_hours_local=issue_hours,
        )
    if scale == "medium_term":
        issue_hours = _normalise_issue_hours_local(issue_hours_local)
        return _windowed_target_time_mean(
            records,
            formula=formula,
            capacity_kw=capacity_kw,
            days_back=10,
            issue_hours_local=issue_hours,
            expected_target_dates=expected_target_dates,
        )
    if scale not in {"day_ahead", "single_point"}:
        raise ValueError(f"Unsupported forecast scale for {rule_tag}: {scale}")

    latest = evaluate_latest_issue(records, capacity_kw=capacity_kw, formula=formula)
    return {
        "rule": rule_tag,
        "status": "formula_only_no_formal_window",
        "selection": "latest_available",
        "summary": latest["summary"],
        "daily": latest["daily"],
    }


def evaluate_east_china_rule(
    records: pd.DataFrame,
    *,
    scale: str,
    capacity_kw: float,
    issue_hours_local: Iterable[int] | None = None,
    expected_target_dates: Iterable[str | pd.Timestamp] | None = None,
) -> dict[str, Any]:
    """Apply East China v1 aggregation to one prediction scale."""
    return _evaluate_with_formula(
        records,
        formula=get_formula("east_china", "v1"),
        scale=scale,
        capacity_kw=capacity_kw,
        issue_hours_local=issue_hours_local,
        expected_target_dates=expected_target_dates,
    )


def evaluate_region_rule(
    records: pd.DataFrame,
    *,
    scale: str,
    capacity_kw: float,
    region: str = "east_china",
    rule_version: str = "v1",
    issue_hours_local: Iterable[int] | None = None,
    expected_target_dates: Iterable[str | pd.Timestamp] | None = None,
) -> dict[str, Any]:
    """Apply a regional accuracy formula to one prediction scale.

    The formula is looked up from the regional_formulas registry by
    ``(region, rule_version)``.
    """
    formula = get_formula(region, rule_version)
    return _evaluate_with_formula(
        records,
        formula=formula,
        scale=scale,
        capacity_kw=capacity_kw,
        issue_hours_local=issue_hours_local,
        expected_target_dates=expected_target_dates,
    )


def evaluate_horizon_curve(records: pd.DataFrame, *, capacity_kw: float) -> list[dict[str, float | int]]:
    """Return generation-time RMSE and accuracy for every prediction horizon."""
    _require_record_columns(records)
    rows: list[dict[str, float | int]] = []
    for horizon, group in records.groupby("horizon_min", sort=True):
        summary = _metric_summary(group, capacity_kw=capacity_kw)
        rows.append({"horizon_min": int(horizon), **summary})
    return rows


def audit_medium_term_coverage(
    dataset: pd.DataFrame,
    *,
    expected_target_dates: Iterable[str | pd.Timestamp],
    timezone: str | None,
    issue_hours_local: Iterable[int] | None = None,
) -> dict[str, Any]:
    """Audit the 10-day, twice-daily issue curves required for medium-term scoring."""
    required = {"issue_time", "target_time", "horizon_min"}
    missing = sorted(required - set(dataset.columns))
    if missing:
        raise KeyError(f"Medium-term coverage audit requires columns: {missing}")

    frame = _with_local_forecast_times(dataset, timezone=timezone)
    expected_days = _normalise_target_dates(expected_target_dates)
    if expected_days is None:
        raise ValueError("Medium-term coverage audit requires configured target dates")
    issue_hours = _normalise_issue_hours_local(issue_hours_local)
    expected_horizons = tuple(
        range(
            _LONG_HORIZON_STEP_MIN,
            10 * 24 * 60 + _LONG_HORIZON_STEP_MIN,
            _LONG_HORIZON_STEP_MIN,
        )
    )
    actual_days = tuple(sorted(pd.Timestamp(day).normalize() for day in frame["target_day"].unique()))
    daily: list[dict[str, Any]] = []
    batches: list[dict[str, Any]] = []

    for target_day in expected_days:
        day_group = frame.loc[frame["target_day"] == target_day]
        day_delta = (target_day - day_group["issue_day"]).dt.days
        selected = day_group.loc[day_delta.between(1, 10)].copy()
        complete_batches = 0
        for issue_time in _expected_issue_times(
            target_day,
            days_back=10,
            issue_hours_local=issue_hours,
        ):
            issue_group = selected.loc[selected["issue_time_local"] == issue_time]
            expected_target_times, expected_batch_horizons = _expected_batch_curve(
                issue_time,
                target_day=target_day,
                horizons_min=expected_horizons,
            )
            complete = _has_complete_target_curve(
                issue_group,
                expected_target_times,
                expected_horizons_min=expected_batch_horizons,
                issue_time=issue_time,
            )
            complete_batches += int(complete)
            batches.append(
                {
                    "target_date_local": target_day.strftime("%Y-%m-%d"),
                    "issue_time": issue_time.isoformat(),
                    "expected_points": len(expected_target_times),
                    "actual_points": int(len(issue_group)),
                    "complete_curve": complete,
                }
            )
        daily.append(
            {
                "date": target_day.strftime("%Y-%m-%d"),
                "complete_batches": complete_batches,
                "expected_batches": 20,
                "incomplete_batches": 20 - complete_batches,
                "complete_window": complete_batches == 20,
            }
        )

    actual_day_set = set(actual_days)
    expected_day_set = set(expected_days)
    complete_days = sum(int(row["complete_window"]) for row in daily)
    return {
        "expected_target_dates": [day.strftime("%Y-%m-%d") for day in expected_days],
        "actual_target_dates": [day.strftime("%Y-%m-%d") for day in actual_days],
        "missing_target_dates": [
            day.strftime("%Y-%m-%d") for day in sorted(expected_day_set - actual_day_set)
        ],
        "unexpected_target_dates": [
            day.strftime("%Y-%m-%d") for day in sorted(actual_day_set - expected_day_set)
        ],
        "expected_target_day_count": len(expected_days),
        "actual_target_day_count": len(actual_days),
        "complete_target_day_count": complete_days,
        "incomplete_target_day_count": len(expected_days) - complete_days,
        "expected_batches_per_target_day": 20,
        "complete_batch_count": int(sum(row["complete_curve"] for row in batches)),
        "expected_batch_count": len(expected_days) * 20,
        "complete": (
            len(expected_days) == 21
            and actual_day_set == expected_day_set
            and complete_days == len(expected_days)
        ),
        "daily": daily,
        "batches": batches,
    }


def _mean_predictions_by_target_time(
    records: pd.DataFrame,
    *,
    expected_horizons_min: tuple[int, ...] | None,
) -> tuple[pd.DataFrame, dict[str, int | None]]:
    """Average available predictions for each target time.

    ``expected_horizons_min`` is used by ultra-short evaluation to require all
    16 prescribed horizons.  Long-horizon evaluation passes ``None`` after its
    issue-curve completeness gate has selected valid records.  A target time
    can then have fewer than six or 20 forecasts near a rolling-window edge.
    """
    grouped: list[dict[str, Any]] = []
    incomplete_count = 0
    for target_time, group in records.groupby("target_time", sort=True):
        if group["target"].nunique(dropna=False) != 1:
            raise ValueError(f"Target values disagree for target_time={target_time}")
        if group["is_generation_time"].nunique(dropna=False) != 1:
            raise ValueError(f"Generation-time flags disagree for target_time={target_time}")
        if expected_horizons_min is not None:
            horizons = tuple(sorted(int(value) for value in group["horizon_min"]))
            if horizons != expected_horizons_min:
                incomplete_count += 1
                continue
        first = group.iloc[0]
        grouped.append(
            {
                "target_time": target_time,
                "target_date_local": first["target_date_local"],
                "target": float(first["target"]),
                "pred_power": float(group["pred_power"].mean()),
                "pred_p10": float(group["pred_p10"].mean()),
                "pred_p90": float(group["pred_p90"].mean()),
                "is_generation_time": bool(first["is_generation_time"]),
                "prediction_count": int(len(group)),
            }
        )
    columns = [
        "target_time",
        "target_date_local",
        "target",
        "pred_power",
        "pred_p10",
        "pred_p90",
        "is_generation_time",
        "prediction_count",
    ]
    prediction_counts = [int(row["prediction_count"]) for row in grouped]
    return pd.DataFrame(grouped, columns=columns), {
        "expected_predictions_per_target": (
            len(expected_horizons_min) if expected_horizons_min is not None else None
        ),
        "complete_target_times": len(grouped),
        "incomplete_target_times": incomplete_count,
        "min_predictions_per_target": min(prediction_counts) if prediction_counts else 0,
        "max_predictions_per_target": max(prediction_counts) if prediction_counts else 0,
    }


def _windowed_target_time_mean(
    records: pd.DataFrame,
    *,
    formula: RegionalFormula,
    capacity_kw: float,
    days_back: int,
    issue_hours_local: tuple[int, int],
    expected_target_dates: Iterable[str | pd.Timestamp] | None = None,
) -> dict[str, Any]:
    frame = _with_local_forecast_times(records, timezone=_record_timezone(records))
    daily_rows: list[dict[str, Any]] = []
    batch_rows: list[dict[str, Any]] = []
    expected_batches = days_back * len(issue_hours_local)
    expected_days = _normalise_target_dates(expected_target_dates)
    actual_days = tuple(sorted(pd.Timestamp(day).normalize() for day in frame["target_day"].unique()))
    expected_day_set = set(expected_days) if expected_days is not None else None
    actual_day_set = set(actual_days)
    target_days = expected_days if expected_days else actual_days

    for target_day in target_days:
        day_group = frame.loc[frame["target_day"] == target_day]
        day_delta = (target_day - day_group["issue_day"]).dt.days
        selected = day_group.loc[day_delta.between(1, days_back)].copy()
        day_batches: list[dict[str, Any]] = []
        complete_batch_records: list[pd.DataFrame] = []
        expected_horizons = tuple(
            range(
                _LONG_HORIZON_STEP_MIN,
                days_back * 24 * 60 + _LONG_HORIZON_STEP_MIN,
                _LONG_HORIZON_STEP_MIN,
            )
        )
        incomplete_batches = 0
        for issue_time in _expected_issue_times(
            target_day,
            days_back=days_back,
            issue_hours_local=issue_hours_local,
        ):
            issue_group = selected.loc[selected["issue_time_local"] == issue_time]
            expected_target_times, expected_batch_horizons = _expected_batch_curve(
                issue_time,
                target_day=target_day,
                horizons_min=expected_horizons,
            )
            if not _has_complete_target_curve(
                issue_group,
                expected_target_times,
                expected_horizons_min=expected_batch_horizons,
                issue_time=issue_time,
            ):
                incomplete_batches += 1
                continue
            batch = {
                "target_date_local": target_day.strftime("%Y-%m-%d"),
                "issue_time": issue_time.isoformat(),
                **_metric_summary(issue_group, capacity_kw=capacity_kw, formula=formula),
            }
            day_batches.append(batch)
            batch_rows.append(batch)
            complete_batch_records.append(issue_group)

        batch_count = len(day_batches)
        complete_records = (
            pd.concat(complete_batch_records, ignore_index=True)
            if complete_batch_records
            else selected.iloc[0:0]
        )
        target_time_means, target_time_coverage = _mean_predictions_by_target_time(
            complete_records,
            expected_horizons_min=None,
        )
        target_time_summary = _metric_summary(target_time_means, capacity_kw=capacity_kw, formula=formula)
        daily_rows.append(
            {
                "date": target_day.strftime("%Y-%m-%d"),
                "n_rows": target_time_summary["n_rows"],
                "n_target_times": target_time_coverage["complete_target_times"],
                "n_batch_rows": int(sum(batch["n_rows"] for batch in day_batches)),
                "n_batches": batch_count,
                "expected_batches": expected_batches,
                "incomplete_batches": incomplete_batches,
                "complete_window": batch_count == expected_batches and incomplete_batches == 0,
                "min_predictions_per_target": target_time_coverage["min_predictions_per_target"],
                "max_predictions_per_target": target_time_coverage["max_predictions_per_target"],
                **target_time_summary,
            }
        )

    rule_tag = f"{formula.region}/{formula.version}"
    complete_days = [row for row in daily_rows if row["complete_window"]]
    if expected_days is None:
        return {
            "rule": rule_tag,
            "status": "applicable" if complete_days else "insufficient_coverage",
            "selection": "target_time_prediction_mean",
            "summary": _long_horizon_day_summary(complete_days, daily_rows),
            "batches": batch_rows,
            "daily": daily_rows,
        }

    exact_target_dates = actual_day_set == expected_day_set
    strict_complete = (
        bool(expected_days)
        and exact_target_dates
        and len(complete_days) == len(expected_days)
    )
    diagnostic_summary = _long_horizon_day_summary(complete_days, daily_rows)
    summary = (
        _long_horizon_day_summary(complete_days, daily_rows)
        if strict_complete
        else _long_horizon_day_summary([], daily_rows)
    )
    coverage = {
        "expected_target_dates": (
            [day.strftime("%Y-%m-%d") for day in expected_days]
            if expected_days is not None
            else None
        ),
        "actual_target_dates": [day.strftime("%Y-%m-%d") for day in actual_days],
        "missing_target_dates": (
            [day.strftime("%Y-%m-%d") for day in sorted(expected_day_set - actual_day_set)]
            if expected_day_set is not None
            else []
        ),
        "unexpected_target_dates": (
            [day.strftime("%Y-%m-%d") for day in sorted(actual_day_set - expected_day_set)]
            if expected_day_set is not None
            else []
        ),
        "expected_target_day_count": len(expected_days) if expected_days is not None else None,
        "actual_target_day_count": len(actual_days),
        "complete_target_day_count": len(complete_days),
        "incomplete_target_day_count": len(daily_rows) - len(complete_days),
        "expected_batches_per_target_day": expected_batches,
    }
    return {
        "rule": rule_tag,
        "status": (
            "applicable"
            if strict_complete
            else "insufficient_coverage"
        ),
        "selection": "target_time_prediction_mean",
        "summary": summary,
        "diagnostic_summary": diagnostic_summary,
        "coverage": coverage,
        "batches": batch_rows,
        "daily": daily_rows,
    }


def _normalise_target_dates(
    values: Iterable[str | pd.Timestamp] | None,
) -> tuple[pd.Timestamp, ...] | None:
    if values is None:
        return None
    dates = tuple(pd.Timestamp(value).normalize() for value in values)
    if len(set(dates)) != len(dates):
        raise ValueError("Expected target dates must be unique")
    return tuple(sorted(dates))


def _long_horizon_day_summary(
    complete_days: list[dict[str, Any]],
    daily_rows: list[dict[str, Any]],
) -> dict[str, float | int]:
    return {
        "n_rows": int(sum(row["n_rows"] for row in complete_days)),
        "n_target_times": int(sum(row["n_target_times"] for row in complete_days)),
        "n_batch_rows": int(sum(row["n_batch_rows"] for row in complete_days)),
        "n_batches": int(sum(row["n_batches"] for row in complete_days)),
        "n_days": len(complete_days),
        "incomplete_days": len(daily_rows) - len(complete_days),
        "rmse_kw": _mean_finite(row["rmse_kw"] for row in complete_days),
        "accuracy_pct": _mean_finite(row["accuracy_pct"] for row in complete_days),
        "interval_nominal_coverage": _P10_P90_NOMINAL_COVERAGE,
        "interval_coverage": _mean_finite(row["interval_coverage"] for row in complete_days),
        "mean_interval_width_kw": _mean_finite(
            row["mean_interval_width_kw"] for row in complete_days
        ),
    }


def _metric_summary(
    frame: pd.DataFrame,
    *,
    capacity_kw: float,
    formula: RegionalFormula | None = None,
) -> dict[str, float | int]:
    generation = frame.loc[frame["is_generation_time"]].copy()
    actual = generation["target"].to_numpy(dtype=np.float64)
    prediction = generation["pred_power"].to_numpy(dtype=np.float64)
    metric_rmse = rmse(actual, prediction)
    if formula is not None:
        accuracy = formula.accuracy_pct(actual, prediction, capacity_kw=capacity_kw)
    else:
        accuracy = east_china_lambda(actual, prediction, capacity_kw=capacity_kw)
    return {
        "n_rows": int(len(generation)),
        "rmse_kw": metric_rmse,
        "accuracy_pct": accuracy,
        **_interval_summary(generation),
    }


def _interval_summary(frame: pd.DataFrame) -> dict[str, float]:
    if frame.empty:
        return {
            "interval_nominal_coverage": _P10_P90_NOMINAL_COVERAGE,
            "interval_coverage": float("nan"),
            "mean_interval_width_kw": float("nan"),
        }
    target = frame["target"].to_numpy(dtype=np.float64)
    lower = frame["pred_p10"].to_numpy(dtype=np.float64)
    upper = frame["pred_p90"].to_numpy(dtype=np.float64)
    return {
        "interval_nominal_coverage": _P10_P90_NOMINAL_COVERAGE,
        "interval_coverage": float(np.mean((target >= lower) & (target <= upper))),
        "mean_interval_width_kw": float(np.mean(upper - lower)),
    }


def _parse_generation_time_flags(values: pd.Series) -> pd.Series:
    """Return strict nullable boolean generation-time flags."""

    def parse(value: object) -> bool | None:
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        if isinstance(value, (int, np.integer)) and value in (0, 1):
            return bool(value)
        if isinstance(value, (float, np.floating)) and np.isfinite(value) and value in (0.0, 1.0):
            return bool(value)
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in {"true", "1"}:
                return True
            if normalized in {"false", "0"}:
                return False
        return None

    return pd.Series(values.map(parse), index=values.index, dtype="boolean")


def _optional_binary_flag(frame: pd.DataFrame, column: str) -> pd.Series:
    """Parse a nullable dataset provenance flag or use false when absent."""
    if column not in frame.columns:
        return pd.Series(False, index=frame.index, dtype="bool")
    parsed = _parse_generation_time_flags(frame[column])
    if parsed.isna().any():
        invalid = int(parsed.isna().sum())
        raise ValueError(f"Prediction record provenance flag {column} has invalid rows={invalid}")
    return parsed.astype("bool")


def _rejection_report(records: pd.DataFrame) -> dict[str, Any]:
    report = records.attrs.get("rejection_report")
    if isinstance(report, dict):
        return {
            "input_rows": int(report.get("input_rows", len(records))),
            "accepted_rows": int(report.get("accepted_rows", len(records))),
            "rejected_rows": int(report.get("rejected_rows", 0)),
            "by_reason": dict(report.get("by_reason") or {}),
        }
    return {
        "input_rows": int(len(records)),
        "accepted_rows": int(len(records)),
        "rejected_rows": 0,
        "by_reason": {},
    }


def _local_wall_times(values: pd.Series, *, timezone: str | None) -> pd.Series:
    """Convert aware timestamps to site-local wall times while retaining naïve local input."""
    timestamps = pd.to_datetime(values, errors="raise")
    if timestamps.dt.tz is None:
        return timestamps
    if timezone:
        timestamps = timestamps.dt.tz_convert(timezone)
    return timestamps.dt.tz_localize(None)


def _with_local_forecast_times(frame: pd.DataFrame, *, timezone: str | None) -> pd.DataFrame:
    """Attach local issue and target timestamps used by long-horizon curve checks."""
    out = frame.copy()
    out["issue_time"] = pd.to_datetime(out["issue_time"], errors="raise")
    out["target_time"] = pd.to_datetime(out["target_time"], errors="raise")
    out["issue_time_local"] = _local_wall_times(out["issue_time"], timezone=timezone)
    out["target_time_local"] = _local_wall_times(out["target_time"], timezone=timezone)
    out["target_day"] = out["target_time_local"].dt.normalize()
    out["issue_day"] = out["issue_time_local"].dt.normalize()
    return out


def _record_timezone(frame: pd.DataFrame) -> str | None:
    if "timezone" not in frame.columns:
        return None
    values = frame["timezone"].dropna().astype(str).str.strip()
    values = values.loc[values != ""].unique()
    if len(values) > 1:
        raise ValueError("Evaluation requires one timezone per prediction record set")
    return str(values[0]) if len(values) else None


def _normalise_issue_hours_local(
    issue_hours_local: Iterable[int] | None,
) -> tuple[int, int]:
    raw_hours = (
        _EAST_CHINA_ISSUE_HOURS_LOCAL
        if issue_hours_local is None
        else tuple(issue_hours_local)
    )
    if (
        len(raw_hours) != 2
        or any(
            isinstance(hour, (bool, np.bool_))
            or not isinstance(hour, (int, np.integer))
            or not 0 <= int(hour) <= 23
            for hour in raw_hours
        )
        or len(set(raw_hours)) != len(raw_hours)
    ):
        raise ValueError("east_china/v1 requires two distinct issue_hours_local values in 0..23")
    return tuple(sorted(int(hour) for hour in raw_hours))


def _expected_issue_times(
    target_day: pd.Timestamp,
    *,
    days_back: int,
    issue_hours_local: tuple[int, int],
) -> tuple[pd.Timestamp, ...]:
    return tuple(
        target_day - pd.Timedelta(days=days_before) + pd.Timedelta(hours=hour)
        for days_before in range(1, days_back + 1)
        for hour in issue_hours_local
    )


def _expected_batch_target_times(
    issue_time: pd.Timestamp,
    *,
    target_day: pd.Timestamp,
    horizons_min: tuple[int, ...],
) -> pd.DatetimeIndex:
    return _expected_batch_curve(
        issue_time,
        target_day=target_day,
        horizons_min=horizons_min,
    )[0]


def _expected_batch_curve(
    issue_time: pd.Timestamp,
    *,
    target_day: pd.Timestamp,
    horizons_min: tuple[int, ...],
) -> tuple[pd.DatetimeIndex, tuple[int, ...]]:
    pairs = tuple(
        (issue_time + pd.Timedelta(minutes=horizon), horizon)
        for horizon in horizons_min
    )
    target_pairs = tuple(
        (target_time, horizon)
        for target_time, horizon in pairs
        if target_time.normalize() == target_day
    )
    return (
        pd.DatetimeIndex(target_time for target_time, _ in target_pairs),
        tuple(horizon for _, horizon in target_pairs),
    )


def _has_complete_target_curve(
    issue_group: pd.DataFrame,
    expected_target_times: pd.DatetimeIndex,
    *,
    expected_horizons_min: tuple[int, ...] | None = None,
    issue_time: pd.Timestamp | None = None,
) -> bool:
    if issue_group.empty or expected_target_times.empty:
        return False
    actual_target_times = pd.DatetimeIndex(issue_group["target_time_local"])
    target_times_complete = (
        len(actual_target_times) == len(expected_target_times)
        and actual_target_times.is_unique
        and actual_target_times.sort_values().equals(expected_target_times.sort_values())
    )
    if not target_times_complete or expected_horizons_min is None:
        return target_times_complete
    actual_horizons = pd.to_numeric(issue_group["horizon_min"], errors="coerce")
    if actual_horizons.isna().any():
        return False
    if tuple(sorted(int(value) for value in actual_horizons)) != expected_horizons_min:
        return False
    if issue_time is None:
        return True
    elapsed_minutes = (
        (issue_group["target_time_local"] - issue_time).dt.total_seconds() / 60.0
    )
    return bool(np.allclose(elapsed_minutes.to_numpy(), actual_horizons.to_numpy(), rtol=0.0, atol=1e-6))


def _mean_finite(values: Iterable[float]) -> float:
    finite = [float(value) for value in values if np.isfinite(value)]
    return float(np.mean(finite)) if finite else float("nan")


def _daily_metrics(
    frame: pd.DataFrame,
    *,
    capacity_kw: float,
    formula: RegionalFormula | None = None,
) -> list[dict[str, float | int | str]]:
    rows: list[dict[str, float | int | str]] = []
    for day, group in frame.groupby("target_date_local", sort=True):
        rows.append({"date": str(day), **_metric_summary(group, capacity_kw=capacity_kw, formula=formula)})
    return rows


def _require_record_columns(frame: pd.DataFrame) -> None:
    missing = sorted(_REQUIRED_COLUMNS - set(frame.columns))
    if missing:
        raise KeyError(f"Evaluation requires prediction record columns: {missing}")
