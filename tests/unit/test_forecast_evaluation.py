"""Focused tests for training-stage forecast evaluation contracts."""

from __future__ import annotations

from datetime import timedelta

import pandas as pd
import pytest

import solar_power_forecast.evaluation as evaluation_api
import solar_power_forecast.evaluation.training_evaluation as forecast_evaluation
from solar_power_forecast.evaluation.training_evaluation import (
    audit_medium_term_coverage,
    evaluate_east_china_rule,
    evaluate_training_records,
    normalise_prediction_records,
)


def _record(
    *,
    issue_time: pd.Timestamp,
    target_time: pd.Timestamp,
    prediction: float,
    target: float = 50.0,
    lower: float | None = None,
    upper: float | None = None,
) -> dict[str, object]:
    return {
        "issue_time": issue_time,
        "target_time": target_time,
        "target_date_local": target_time.strftime("%Y-%m-%d"),
        "horizon_min": int((target_time - issue_time).total_seconds() // 60),
        "target": target,
        "pred_power": prediction,
        "pred_p10": prediction - 2.0 if lower is None else lower,
        "pred_p90": prediction + 2.0 if upper is None else upper,
        "is_generation_time": True,
    }


def _window_records(
    *,
    days_back: int,
    issue_hours_local: tuple[int, ...] = (8, 20),
    target_day: pd.Timestamp = pd.Timestamp("2026-07-20"),
) -> pd.DataFrame:
    max_horizon_min = 4320 if days_back == 3 else 14400
    target_times = pd.date_range(
        target_day,
        target_day + pd.Timedelta(days=1) - pd.Timedelta(minutes=15),
        freq="15min",
    )
    rows: list[dict[str, object]] = []
    error = 1.0
    for days_before in range(1, days_back + 1):
        issue_day = target_day - pd.Timedelta(days=days_before)
        for hour in issue_hours_local:
            issue_time = issue_day + pd.Timedelta(hours=hour)
            for target_time in target_times:
                horizon_min = int((target_time - issue_time).total_seconds() // 60)
                if horizon_min <= 0 or horizon_min > max_horizon_min:
                    continue
                rows.append(
                    _record(
                        issue_time=issue_time,
                        target_time=target_time,
                        prediction=50.0 + error,
                    )
                )
            error += 1.0

    stale_issue = target_day - pd.Timedelta(days=days_back + 1) + pd.Timedelta(hours=20)
    rows.append(
        _record(
            issue_time=stale_issue,
            target_time=target_day + pd.Timedelta(hours=8),
            prediction=100.0,
        )
    )
    return pd.DataFrame(rows)


def _medium_term_records_for_days(target_days: pd.DatetimeIndex) -> pd.DataFrame:
    return pd.concat(
        [_window_records(days_back=10, target_day=target_day) for target_day in target_days],
        ignore_index=True,
    )


def _prediction_input(
    *,
    issue_time: pd.Timestamp,
    horizon_min: int,
    **overrides: object,
) -> dict[str, object]:
    row: dict[str, object] = {
        "issue_time": issue_time,
        "target_time": issue_time + pd.Timedelta(minutes=horizon_min),
        "horizon_min": horizon_min,
        "target": 50.0,
        "pred_power": 49.0,
        "pred_p10": 45.0,
        "pred_p90": 55.0,
        "is_generation_time": True,
    }
    row.update(overrides)
    return row


def _normalise(frame: pd.DataFrame) -> pd.DataFrame:
    return normalise_prediction_records(
        frame,
        site="hangyan",
        scale="ultra_short",
        run_id="run-1",
        timezone="Asia/Shanghai",
        capacity_kw=100.0,
    )


def test_normalise_prediction_records_requires_quantile_columns() -> None:
    issue_time = pd.Timestamp("2026-07-20 08:00")
    frame = pd.DataFrame(
        [
            {
                "issue_time": issue_time,
                "target_time": issue_time + timedelta(minutes=15),
                "horizon_min": 15,
                "target": 50.0,
                "pred_power": 49.0,
                "is_generation_time": True,
            }
        ]
    )

    with pytest.raises(KeyError, match="pred_p10.*pred_p90"):
        normalise_prediction_records(
            frame,
            site="hangyan",
            scale="ultra_short",
            run_id="run-1",
            timezone="Asia/Shanghai",
            capacity_kw=100.0,
        )


def test_normalise_prediction_records_derives_local_target_date() -> None:
    issue_time = pd.Timestamp("2026-07-20 08:00")
    frame = pd.DataFrame(
        [
            {
                "issue_time": issue_time,
                "target_time": issue_time + timedelta(minutes=15),
                "horizon_min": 15,
                "target": 50.0,
                "pred_power": 49.0,
                "pred_p10": 45.0,
                "pred_p90": 55.0,
                "is_generation_time": True,
            }
        ]
    )

    records = normalise_prediction_records(
        frame,
        site="hangyan",
        scale="ultra_short",
        run_id="run-1",
        timezone="Asia/Shanghai",
        capacity_kw=100.0,
    )

    assert records.loc[0, "target_date_local"] == "2026-07-20"
    assert records.loc[0, "interval_method"] == "lightgbm_quantile"
    assert bool(records.loc[0, "is_interpolated_target"]) is False


def test_normalise_and_metrics_mark_interpolated_target_rows() -> None:
    issue_time = pd.Timestamp("2026-07-20 08:00")
    records = normalise_prediction_records(
        pd.DataFrame(
            [
                _prediction_input(
                    issue_time=issue_time,
                    horizon_min=15,
                    is_interpolated_issue=1,
                    is_interpolated_target=1,
                )
            ]
        ),
        site="hangyan",
        scale="ultra_short",
        run_id="run-1",
        timezone="Asia/Shanghai",
        capacity_kw=100.0,
    )

    metrics = evaluate_training_records(records, scale="ultra_short", capacity_kw=100.0)

    assert bool(records.loc[0, "is_interpolated_issue"]) is True
    assert bool(records.loc[0, "is_interpolated_target"]) is True
    assert metrics["pv_interpolation"]["target_contains_linear_interpolation"] is True
    assert metrics["pv_interpolation"]["interpolated_target_rows"] == 1
    assert metrics["pv_interpolation"]["formal_target_population"] == "observed_only"
    assert metrics["pv_interpolation"]["observed_target_generation_time"]["n_rows"] == 0


def test_normalise_prediction_records_parses_generation_flags_strictly() -> None:
    issue_time = pd.Timestamp("2026-07-20 08:00")
    frame = pd.DataFrame(
        [
            {
                "issue_time": issue_time,
                "target_time": issue_time + timedelta(minutes=15 + index * 15),
                "horizon_min": 15 + index * 15,
                "target": 50.0,
                "pred_power": 49.0,
                "pred_p10": 45.0,
                "pred_p90": 55.0,
                "is_generation_time": flag,
            }
            for index, flag in enumerate(("False", "True"))
        ]
    )

    records = normalise_prediction_records(
        frame,
        site="hangyan",
        scale="ultra_short",
        run_id="run-1",
        timezone="Asia/Shanghai",
        capacity_kw=100.0,
    )

    assert records["is_generation_time"].tolist() == [False, True]


def test_normalise_prediction_records_rejects_missing_generation_flag_with_count() -> None:
    issue_time = pd.Timestamp("2026-07-20 08:00")
    frame = pd.DataFrame(
        [
            {
                "issue_time": issue_time,
                "target_time": issue_time + timedelta(minutes=15),
                "horizon_min": 15,
                "target": 50.0,
                "pred_power": 49.0,
                "pred_p10": 45.0,
                "pred_p90": 55.0,
                "is_generation_time": None,
            }
        ]
    )

    records = _normalise(frame)

    assert records.empty
    assert records.attrs["rejection_report"] == {
        "input_rows": 1,
        "accepted_rows": 0,
        "rejected_rows": 1,
        "by_reason": {"is_generation_time": 1},
    }


def test_normalise_prediction_records_classifies_invalid_rows_and_deduplicates_total() -> None:
    issue_time = pd.Timestamp("2026-07-20 08:00")
    frame = pd.DataFrame(
        [
            _prediction_input(issue_time=issue_time, horizon_min=15),
            _prediction_input(issue_time=issue_time, horizon_min=30, target=None),
            _prediction_input(issue_time=issue_time, horizon_min=45, pred_power=float("inf")),
            _prediction_input(
                issue_time=issue_time,
                horizon_min=60,
                pred_p10=None,
                pred_p90=float("-inf"),
            ),
            _prediction_input(
                issue_time=issue_time,
                horizon_min=75,
                is_generation_time="unknown",
            ),
            _prediction_input(
                issue_time=issue_time,
                horizon_min=90,
                pred_p10=51.0,
                pred_power=50.0,
                pred_p90=49.0,
            ),
        ]
    )

    records = _normalise(frame)

    assert records["horizon_min"].tolist() == [15]
    assert records.attrs["rejection_report"] == {
        "input_rows": 6,
        "accepted_rows": 1,
        "rejected_rows": 5,
        "by_reason": {
            "target": 1,
            "pred_power": 1,
            "pred_p10": 1,
            "pred_p90": 1,
            "is_generation_time": 1,
            "interval_order": 1,
        },
    }


def test_normalise_prediction_records_rejects_interval_crossing_without_reordering() -> None:
    issue_time = pd.Timestamp("2026-07-20 08:00")
    frame = pd.DataFrame(
        [
            _prediction_input(
                issue_time=issue_time,
                horizon_min=15,
                pred_p10=50.0,
                pred_power=49.0,
            ),
            _prediction_input(
                issue_time=issue_time,
                horizon_min=30,
                pred_power=56.0,
                pred_p90=55.0,
            ),
        ]
    )

    records = _normalise(frame)

    assert records.empty
    assert records.attrs["rejection_report"]["by_reason"] == {"interval_order": 2}


def test_normalise_prediction_records_time_contract_failure_includes_count() -> None:
    issue_time = pd.Timestamp("2026-07-20 08:00")
    row = _prediction_input(issue_time=issue_time, horizon_min=15)
    row["target_time"] = issue_time + pd.Timedelta(minutes=30)

    with pytest.raises(ValueError, match=r"time contract.*1"):
        _normalise(pd.DataFrame([row]))


def test_normalise_prediction_records_rejects_ten_millisecond_time_mismatch() -> None:
    issue_time = pd.Timestamp("2026-07-20 08:00")
    row = _prediction_input(issue_time=issue_time, horizon_min=30)
    row["target_time"] += pd.Timedelta(milliseconds=10)

    with pytest.raises(ValueError, match=r"time contract.*1"):
        _normalise(pd.DataFrame([row]))


def test_normalise_prediction_records_duplicate_key_failure_includes_row_count() -> None:
    issue_time = pd.Timestamp("2026-07-20 08:00")
    row = _prediction_input(issue_time=issue_time, horizon_min=15)

    with pytest.raises(ValueError, match=r"duplicate.*2"):
        _normalise(pd.DataFrame([row, row.copy()]))


def test_normalise_prediction_records_converts_aware_time_to_site_date() -> None:
    issue_time = pd.Timestamp("2026-07-20 16:00", tz="UTC")
    frame = pd.DataFrame(
        [
            {
                "issue_time": issue_time,
                "target_time": issue_time + timedelta(minutes=15),
                "horizon_min": 15,
                "target": 50.0,
                "pred_power": 49.0,
                "pred_p10": 45.0,
                "pred_p90": 55.0,
                "is_generation_time": True,
            }
        ]
    )

    records = normalise_prediction_records(
        frame,
        site="hangyan",
        scale="ultra_short",
        run_id="run-1",
        timezone="Asia/Shanghai",
        capacity_kw=100.0,
    )

    assert records.loc[0, "target_date_local"] == "2026-07-21"
    assert records.loc[0, "issue_slot"] == "00:00"


def test_east_china_ultra_short_uses_only_complete_16_prediction_groups() -> None:
    target_complete = pd.Timestamp("2026-07-20 12:00")
    target_incomplete = pd.Timestamp("2026-07-20 12:15")
    rows = [
        _record(
            issue_time=target_complete - pd.Timedelta(minutes=15 * horizon),
            target_time=target_complete,
            prediction=40.0 + horizon,
        )
        for horizon in range(1, 17)
    ]
    rows.extend(
        _record(
            issue_time=target_incomplete - pd.Timedelta(minutes=15 * horizon),
            target_time=target_incomplete,
            prediction=45.0,
        )
        for horizon in range(1, 16)
    )

    result = evaluate_east_china_rule(
        pd.DataFrame(rows),
        scale="ultra_short",
        capacity_kw=100.0,
    )

    assert result["rule"] == "east_china/v1"
    assert result["summary"]["n_target_times"] == 1
    assert result["coverage"]["complete_target_times"] == 1
    assert result["coverage"]["incomplete_target_times"] == 1
    assert result["summary"]["interval_coverage"] == pytest.approx(1.0)
    assert result["summary"]["interval_nominal_coverage"] == pytest.approx(0.8)
    assert result["summary"]["mean_interval_width_kw"] == pytest.approx(4.0)


def test_east_china_ultra_short_requires_exact_15_to_240_minute_horizons() -> None:
    target_time = pd.Timestamp("2026-07-20 12:00")
    rows = [
        _record(
            issue_time=target_time - pd.Timedelta(minutes=horizon_min),
            target_time=target_time,
            prediction=49.0,
        )
        for horizon_min in range(30, 270, 15)
    ]

    result = evaluate_east_china_rule(
        pd.DataFrame(rows),
        scale="ultra_short",
        capacity_kw=100.0,
    )

    assert result["status"] == "insufficient_coverage"
    assert result["coverage"]["complete_target_times"] == 0
    assert result["coverage"]["incomplete_target_times"] == 1


@pytest.mark.parametrize(
    ("scale", "days_back", "expected_batches"),
    [("short_term", 3, 6), ("medium_term", 10, 20)],
)
def test_east_china_long_horizon_uses_target_time_prediction_mean_with_batch_gate(
    scale: str,
    days_back: int,
    expected_batches: int,
) -> None:
    target_day = pd.Timestamp("2026-07-20")
    records = _window_records(days_back=days_back, target_day=target_day)
    result = evaluate_east_china_rule(
        records,
        scale=scale,
        capacity_kw=100.0,
    )
    expected_issue_times = [
        target_day - pd.Timedelta(days=days_before) + pd.Timedelta(hours=hour)
        for days_before in range(1, days_back + 1)
        for hour in (8, 20)
    ]
    selected = records.loc[
        records["target_time"].dt.normalize().eq(target_day)
        & records["issue_time"].isin(expected_issue_times)
    ]
    target_time_means = selected.groupby("target_time", as_index=False).agg(
        target=("target", "first"),
        pred_power=("pred_power", "mean"),
    )
    expected_rmse_kw = float(
        ((target_time_means["target"] - target_time_means["pred_power"]) ** 2).mean() ** 0.5
    )
    expected_accuracy_pct = 100.0 * (1.0 - expected_rmse_kw / 100.0)
    batch_accuracy_mean = 100.0 - sum(range(1, expected_batches + 1)) / expected_batches

    assert result["rule"] == "east_china/v1"
    assert result["selection"] == "target_time_prediction_mean"
    assert result["summary"]["n_batches"] == expected_batches
    assert result["summary"]["n_rows"] == 96
    assert result["summary"]["n_target_times"] == 96
    assert result["daily"][0]["n_batches"] == expected_batches
    assert result["daily"][0]["complete_window"] is True
    assert result["daily"][0]["n_rows"] == 96
    assert result["daily"][0]["n_batch_rows"] > result["daily"][0]["n_rows"]
    assert result["daily"][0]["min_predictions_per_target"] == expected_batches - 2
    assert result["daily"][0]["max_predictions_per_target"] == expected_batches
    assert result["daily"][0]["rmse_kw"] == pytest.approx(expected_rmse_kw)
    assert result["daily"][0]["accuracy_pct"] == pytest.approx(expected_accuracy_pct)
    assert result["daily"][0]["accuracy_pct"] != pytest.approx(batch_accuracy_mean)


def test_medium_term_formal_score_requires_exact_21_day_manifest_contract() -> None:
    expected_days = pd.date_range("2026-07-20", periods=21, freq="D")
    records = _medium_term_records_for_days(expected_days)

    result = evaluate_east_china_rule(
        records,
        scale="medium_term",
        capacity_kw=100.0,
        expected_target_dates=expected_days,
    )

    assert result["status"] == "applicable"
    assert result["summary"]["n_days"] == 21
    assert result["summary"]["n_batches"] == 420
    assert result["coverage"] == {
        "expected_target_dates": [day.strftime("%Y-%m-%d") for day in expected_days],
        "actual_target_dates": [day.strftime("%Y-%m-%d") for day in expected_days],
        "missing_target_dates": [],
        "unexpected_target_dates": [],
        "expected_target_day_count": 21,
        "actual_target_day_count": 21,
        "complete_target_day_count": 21,
        "incomplete_target_day_count": 0,
        "expected_batches_per_target_day": 20,
    }


def test_medium_term_coverage_audit_requires_21_days_and_20_complete_curves() -> None:
    expected_days = pd.date_range("2026-07-20", periods=21, freq="D")

    audit = audit_medium_term_coverage(
        _medium_term_records_for_days(expected_days),
        expected_target_dates=expected_days,
        timezone=None,
    )

    assert audit["complete"] is True
    assert audit["complete_target_day_count"] == 21
    assert audit["complete_batch_count"] == 420
    assert all(day["complete_batches"] == 20 for day in audit["daily"])


def test_medium_term_coverage_audit_rejects_wrong_horizon_pairing() -> None:
    target_day = pd.Timestamp("2026-07-20")
    records = _window_records(days_back=10, target_day=target_day)
    row = records.index[
        (records["issue_time"] == pd.Timestamp("2026-07-19 08:00"))
        & (records["target_time"] == pd.Timestamp("2026-07-20 00:00"))
    ][0]
    records.loc[row, "horizon_min"] += 15

    audit = audit_medium_term_coverage(
        records,
        expected_target_dates=[target_day],
        timezone=None,
    )

    assert audit["complete"] is False
    assert audit["daily"][0]["complete_batches"] == 19
    assert audit["batches"][0]["complete_curve"] is False


def test_medium_term_missing_manifest_day_is_diagnostic_only() -> None:
    expected_days = pd.date_range("2026-07-20", periods=21, freq="D")
    records = _medium_term_records_for_days(expected_days[:-1])

    result = evaluate_east_china_rule(
        records,
        scale="medium_term",
        capacity_kw=100.0,
        expected_target_dates=expected_days,
    )

    assert result["status"] == "insufficient_coverage"
    assert result["summary"]["n_days"] == 0
    assert result["diagnostic_summary"]["n_days"] == 20
    assert result["coverage"]["missing_target_dates"] == ["2026-08-09"]
    assert result["daily"][-1]["n_batches"] == 0
    assert result["daily"][-1]["incomplete_batches"] == 20


def test_medium_term_without_manifest_contract_is_diagnostic_only() -> None:
    records = _window_records(days_back=10)

    result = evaluate_east_china_rule(
        records,
        scale="medium_term",
        capacity_kw=100.0,
        expected_target_dates=(),
    )

    assert result["status"] == "insufficient_coverage"
    assert result["summary"]["n_days"] == 0
    assert result["diagnostic_summary"]["n_days"] == 1
    assert result["coverage"]["expected_target_dates"] == []
    assert result["coverage"]["unexpected_target_dates"] == ["2026-07-20"]


def test_medium_term_incomplete_curve_is_diagnostic_only() -> None:
    expected_days = pd.date_range("2026-07-20", periods=21, freq="D")
    records = _medium_term_records_for_days(expected_days)
    issue_time = pd.Timestamp("2026-07-19 08:00")
    incomplete_row = records.index[
        (records["issue_time"] == issue_time)
        & (records["target_time"] == pd.Timestamp("2026-07-20 00:00"))
    ][0]

    result = evaluate_east_china_rule(
        records.drop(index=incomplete_row),
        scale="medium_term",
        capacity_kw=100.0,
        expected_target_dates=expected_days,
    )

    assert result["status"] == "insufficient_coverage"
    assert result["summary"]["n_batches"] == 0
    assert result["diagnostic_summary"]["n_batches"] == 400
    assert result["coverage"]["complete_target_day_count"] == 20
    assert result["daily"][0]["n_batches"] == 19


def test_training_evaluation_uses_configured_issue_schedule() -> None:
    records = _window_records(days_back=3, issue_hours_local=(7, 19))

    result = evaluate_training_records(
        records,
        scale="short_term",
        capacity_kw=100.0,
        issue_hours_local=(7, 19),
    )

    regional = result["east_china_rule"]
    assert regional["status"] == "applicable"
    assert regional["summary"]["n_batches"] == 6
    assert regional["daily"][0]["complete_window"] is True


def test_short_term_requires_fixed_issue_schedule_and_complete_curves() -> None:
    records = _window_records(days_back=3)
    expected_issue = pd.Timestamp("2026-07-17 08:00")
    records.loc[records["issue_time"] == expected_issue, "issue_time"] = pd.Timestamp(
        "2026-07-17 09:00"
    )
    records["horizon_min"] = (
        (records["target_time"] - records["issue_time"]).dt.total_seconds() // 60
    ).astype(int)

    result = evaluate_east_china_rule(
        records,
        scale="short_term",
        capacity_kw=100.0,
    )

    assert result["status"] == "insufficient_coverage"
    assert result["daily"][0]["complete_window"] is False
    assert result["daily"][0]["n_batches"] == 5


def test_short_term_rejects_batch_with_missing_target_timestamp() -> None:
    records = _window_records(days_back=3)
    issue = pd.Timestamp("2026-07-18 08:00")
    row_to_drop = records.index[records["issue_time"] == issue][0]

    result = evaluate_east_china_rule(
        records.drop(index=row_to_drop),
        scale="short_term",
        capacity_kw=100.0,
    )

    assert result["status"] == "insufficient_coverage"
    assert result["daily"][0]["complete_window"] is False
    assert result["daily"][0]["incomplete_batches"] == 1


def test_short_term_rejects_target_timestamp_missing_from_every_batch() -> None:
    records = _window_records(days_back=3)
    missing_target_time = pd.Timestamp("2026-07-20 08:00")

    result = evaluate_east_china_rule(
        records.loc[records["target_time"] != missing_target_time],
        scale="short_term",
        capacity_kw=100.0,
    )

    assert result["status"] == "insufficient_coverage"
    assert result["daily"][0]["complete_window"] is False
    assert result["daily"][0]["incomplete_batches"] == 6


def test_day_ahead_uses_formula_with_latest_available_prediction() -> None:
    target_time = pd.Timestamp("2026-07-20 12:00")
    records = pd.DataFrame(
        [
            _record(
                issue_time=pd.Timestamp("2026-07-19 08:00"),
                target_time=target_time,
                prediction=40.0,
            ),
            _record(
                issue_time=pd.Timestamp("2026-07-19 20:00"),
                target_time=target_time,
                prediction=48.0,
            ),
        ]
    )

    result = forecast_evaluation.evaluate_region_rule(
        records,
        scale="day_ahead",
        capacity_kw=100.0,
        region="east_china",
        rule_version="v1",
    )

    assert result["status"] == "formula_only_no_formal_window"
    assert result["selection"] == "latest_available"
    assert result["summary"]["rmse_kw"] == pytest.approx(2.0)


def test_single_point_uses_latest_available_prediction_across_local_day() -> None:
    target_time = pd.Timestamp("2026-07-20 00:05")
    records = pd.DataFrame(
        [
            _record(
                issue_time=pd.Timestamp("2026-07-19 23:50"),
                target_time=target_time,
                prediction=40.0,
            ),
            _record(
                issue_time=pd.Timestamp("2026-07-20 00:04"),
                target_time=target_time,
                prediction=49.0,
            ),
        ]
    )

    result = forecast_evaluation.evaluate_region_rule(
        records,
        scale="single_point",
        capacity_kw=100.0,
    )

    assert result["status"] == "formula_only_no_formal_window"
    assert result["selection"] == "latest_available"
    assert result["summary"]["rmse_kw"] == pytest.approx(1.0)


def test_unknown_region_rule_fails_explicitly() -> None:
    records = _window_records(days_back=3)

    with pytest.raises(ValueError, match="Unknown regional formula"):
        forecast_evaluation.evaluate_region_rule(
            records,
            scale="short_term",
            capacity_kw=100.0,
            region="unknown",
            rule_version="v1",
        )


def test_region_rule_is_part_of_evaluation_public_api() -> None:
    assert evaluation_api.evaluate_region_rule is forecast_evaluation.evaluate_region_rule


@pytest.mark.parametrize(
    "scale",
    ["single_point", "ultra_short", "day_ahead", "short_term", "medium_term"],
)
def test_training_metrics_preserve_rejections_when_all_records_are_rejected(
    scale: str,
) -> None:
    issue_time = pd.Timestamp("2026-07-20 08:00")
    records = _normalise(
        pd.DataFrame(
            [_prediction_input(issue_time=issue_time, horizon_min=15, target=None)]
        )
    )

    result = evaluate_training_records(
        records,
        scale=scale,
        capacity_kw=100.0,
    )

    assert result["rejections"] == {
        "input_rows": 1,
        "accepted_rows": 0,
        "rejected_rows": 1,
        "by_reason": {"target": 1},
    }
    assert result["raw_generation_time"]["n_rows"] == 0
    assert result["latest_available"]["summary"]["n_rows"] == 0
    assert result["horizon_curve"] == []


def test_training_metrics_include_latest_horizon_and_interval_statistics() -> None:
    records = _window_records(days_back=3)

    result = evaluate_training_records(
        records,
        scale="short_term",
        capacity_kw=100.0,
    )

    assert set(result) == {
        "rejections",
        "raw_generation_time",
        "east_china_rule",
        "latest_available",
        "horizon_curve",
        "pv_interpolation",
    }
    assert result["rejections"] == {
        "input_rows": len(records),
        "accepted_rows": len(records),
        "rejected_rows": 0,
        "by_reason": {},
    }
    assert "interval_coverage" in result["raw_generation_time"]
    assert "mean_interval_width_kw" in result["horizon_curve"][0]
