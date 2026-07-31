"""Unit tests for dataset missing-value manifests."""

from __future__ import annotations

import pandas as pd
import pytest

from solar_power_forecast.data.missing_values import _resolve_strategy, missing_report


def test_missing_report_includes_zero_missing_columns() -> None:
    frame = pd.DataFrame(
        {
            "pv_power_kw": [12.0, None],
            "weather_temperature_2m": [20.0, 21.0],
        }
    )

    report = missing_report(frame, label="unit")

    assert report["columns"]["weather_temperature_2m"] == {
        "n_missing": 0,
        "pct": 0.0,
        "strategy": "keep_nan",
    }


@pytest.mark.parametrize(
    ("column", "expected"),
    [
        ("csi_issue", "drop"),
        ("csi_delta2_1", "drop"),
        ("csi_d1_rollmean_5", "drop"),
        ("csi_d2_rollstd_15", "drop"),
        ("csi_roll_std_15", "drop"),
        ("ramp_count_15", "drop"),
        ("ramp_count_60", "drop"),
        ("weather_soft_0", "fill_uniform"),
        ("weather_prev_day_soft_0", "fill_uniform"),
        ("weather_temperature_2m", "keep_nan"),
    ],
)
def test_resolves_required_and_weather_strategies(column: str, expected: str) -> None:
    assert _resolve_strategy(column) == expected
