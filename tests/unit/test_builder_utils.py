from __future__ import annotations

import pandas as pd
import pytest

from solar_power_forecast.data.dataset_build_utils import build_test_target_date_contract, valid_pv_dates


@pytest.mark.parametrize(
    ("frequency", "required_records"),
    [("1min", 1_008), ("15min", 68)],
)
def test_valid_pv_dates_uses_frequency_aware_coverage_threshold(
    frequency: str,
    required_records: int,
):
    valid_date = pd.Timestamp("2026-01-01")
    incomplete_date = pd.Timestamp("2026-01-02")
    pv = pd.DataFrame(
        {
            "date": [valid_date] * required_records + [incomplete_date] * (required_records - 1),
            "pv_power_kw": [1.0] * (required_records * 2 - 1),
        }
    )

    assert valid_pv_dates(pv, frequency=frequency) == {valid_date}


def test_test_target_date_contract_records_matching_dates() -> None:
    contract = build_test_target_date_contract(
        {pd.Timestamp("2026-01-02"), pd.Timestamp("2026-01-01")},
        {pd.Timestamp("2026-01-01 12:00"), pd.Timestamp("2026-01-02 08:00")},
    )

    assert contract == {
        "configured_test_dates": ["2026-01-01", "2026-01-02"],
        "actual_test_target_dates": ["2026-01-01", "2026-01-02"],
        "missing_test_target_dates": [],
        "unexpected_test_target_dates": [],
        "configured_test_date_count": 2,
        "actual_test_target_date_count": 2,
    }


def test_test_target_date_contract_rejects_missing_or_unexpected_dates() -> None:
    with pytest.raises(ValueError, match="missing=\\['2026-01-02'\\].*unexpected=\\['2026-01-03'\\]"):
        build_test_target_date_contract(
            {pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-02")},
            {pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-03")},
        )
