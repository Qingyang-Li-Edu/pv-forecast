"""Configuration contract for complete daily short- and medium-term curves."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from solar_power_forecast.configs import DatasetBuildConfig, PipelineConfig


ROOT = Path(__file__).resolve().parents[2]
CURVE_CASES = (
    ("short_term", 96 * 60, 384, 3, 6),
    ("medium_term", 256 * 60, 1024, 10, 20),
)


def _complete_daily_issue_times(
    *,
    target_date: pd.Timestamp,
    issue_hours: tuple[int, ...],
    horizons: tuple[int, ...],
) -> list[pd.Timestamp]:
    full_day = pd.date_range(target_date, periods=96, freq="15min")
    complete: list[pd.Timestamp] = []

    for issue_date in pd.date_range(target_date - pd.Timedelta(days=14), target_date, freq="D"):
        for hour in issue_hours:
            issue_time = issue_date + pd.Timedelta(hours=hour)
            target_times = issue_time + pd.to_timedelta(horizons, unit="min")
            if full_day.isin(target_times).all():
                complete.append(issue_time)

    return complete


@pytest.mark.parametrize("site", ("hangyan", "stanford"))
@pytest.mark.parametrize(
    ("scale", "max_horizon_min", "prediction_length", "lookback_days", "curve_count"),
    CURVE_CASES,
)
def test_long_horizon_configs_form_required_complete_natural_day_curves(
    site: str,
    scale: str,
    max_horizon_min: int,
    prediction_length: int,
    lookback_days: int,
    curve_count: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("SOLAR_DATA_ROOT", raising=False)
    training = PipelineConfig.from_yaml(ROOT / "configs" / f"{site}_{scale}.yaml")
    build = DatasetBuildConfig.from_yaml(ROOT / "configs" / "dataset_build" / f"{site}_{scale}.yaml").raw

    assert training.data.issue_hours_local == (8, 20)
    assert tuple(build["time"]["issue_hours_local"]) == training.data.issue_hours_local
    assert training.scale.freq == "15min"
    assert training.scale.horizon_minutes == tuple(range(15, max_horizon_min + 1, 15))
    assert training.scale.prediction_length == prediction_length == len(training.scale.horizon_minutes)
    assert tuple(build["time"]["horizon_minutes"]) == training.scale.horizon_minutes

    target_date = pd.Timestamp("2026-07-20")
    complete_issues = _complete_daily_issue_times(
        target_date=target_date,
        issue_hours=training.data.issue_hours_local,
        horizons=training.scale.horizon_minutes,
    )
    expected_issues = [
        target_date - pd.Timedelta(days=days) + pd.Timedelta(hours=hour)
        for days in range(lookback_days, 0, -1)
        for hour in (8, 20)
    ]

    assert complete_issues == expected_issues
    assert len(complete_issues) == curve_count
