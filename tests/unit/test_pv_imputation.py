"""Tests for explicit bounded PV linear interpolation."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from solar_power_forecast.data.pv_imputation import (
    dataset_pv_imputation_summary,
    materialize_linear_pv,
    pv_imputation_provenance,
)
from solar_power_forecast.data.pv_loader import load_pv


def test_materialize_linear_pv_marks_only_bounded_internal_gaps(tmp_path: Path) -> None:
    source = tmp_path / "pv.csv"
    output = tmp_path / "pv_linear.csv"
    original = pd.DataFrame(
        {
            "timestamp": [
                "2026-01-01 00:00:00",
                "2026-01-01 00:03:00",
                "2026-01-01 00:07:00",
                "2026-01-01 00:08:00",
            ],
            "pv_power_kw": [0.0, 3.0, 7.0, 8.0],
        }
    )
    original.to_csv(source, index=False)

    metadata = materialize_linear_pv(source, output, max_gap_minutes=2)

    result = pd.read_csv(output, parse_dates=["timestamp"]).set_index("timestamp")
    pd.testing.assert_frame_equal(pd.read_csv(source), original)
    assert result.loc[pd.Timestamp("2026-01-01 00:01"), "pv_power_kw"] == 1.0
    assert result.loc[pd.Timestamp("2026-01-01 00:02"), "pv_power_kw"] == 2.0
    assert result.loc[pd.Timestamp("2026-01-01 00:01"), "pv_power_kw_observed"] != result.loc[
        pd.Timestamp("2026-01-01 00:01"), "pv_power_kw_observed"
    ]
    assert result.loc[pd.Timestamp("2026-01-01 00:01"), "pv_is_interpolated"] == 1
    assert result.loc[pd.Timestamp("2026-01-01 00:02"), "pv_interpolation_gap_minutes"] == 2
    assert result.loc[pd.Timestamp("2026-01-01 00:04"), "pv_is_interpolated"] == 0
    assert pd.isna(result.loc[pd.Timestamp("2026-01-01 00:04"), "pv_power_kw"])
    assert pd.isna(result.loc[pd.Timestamp("2026-01-01 00:06"), "pv_power_kw"])
    assert metadata["summary"] == {
        "input_rows": 4,
        "output_rows": 9,
        "observed_rows": 4,
        "interpolated_rows": 2,
        "unfilled_missing_rows": 3,
        "interpolated_block_count": 1,
        "unfilled_missing_block_count": 1,
    }
    assert json.loads(output.with_suffix(".meta.json").read_text(encoding="utf-8"))["method"] == "time_linear"
    assert metadata["data_quality_notice"] == {
        "contains_synthetic_values": True,
        "source_observations_preserved": True,
        "synthetic_value_flag": "pv_is_interpolated",
        "formal_score_target_policy": "observed_only",
        "all_target_score_role": "coverage_diagnostic",
    }


def test_linear_pv_provenance_and_loader_preserve_marks(tmp_path: Path) -> None:
    source = tmp_path / "pv.csv"
    output = tmp_path / "pv_linear.csv"
    pd.DataFrame(
        {
            "timestamp": ["2026-01-01 00:00", "2026-01-01 00:02"],
            "pv_power_kw": [0.0, 2.0],
        }
    ).to_csv(source, index=False)
    materialize_linear_pv(source, output, max_gap_minutes=1)

    loaded = load_pv(output, timestamp_format=None)
    interpolated = loaded.loc[loaded["timestamp"] == pd.Timestamp("2026-01-01 00:01")].iloc[0]
    assert interpolated["pv_power_kw"] == 1.0
    assert pd.isna(interpolated["pv_power_kw_observed"])
    assert interpolated["pv_is_interpolated"] == 1
    assert interpolated["pv_interpolation_gap_minutes"] == 1

    provenance = pv_imputation_provenance(output)
    assert provenance["status"] == "applied"
    assert provenance["interpolated_rows"] == 1
    assert provenance["data_quality_notice"]["formal_score_target_policy"] == "observed_only"
    summary = dataset_pv_imputation_summary(
        pd.DataFrame(
            {
                "split": ["train", "test"],
                "is_interpolated_issue": [0, 1],
                "is_interpolated_target": [0, 1],
            }
        ),
        provenance=provenance,
    )
    assert summary["target_contains_linear_interpolation"] is True
    assert summary["interpolated_target_rows"] == 1
    assert summary["splits"]["test"]["interpolated_issue_rows"] == 1
    assert summary["score_disclosure"]["formal_target_population"] == "observed_only"
