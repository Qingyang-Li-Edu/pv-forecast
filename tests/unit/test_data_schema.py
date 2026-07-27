"""Tests for PVForecastDataset data contract."""

import pandas as pd
import pytest

from solar_power_forecast.data.data_schema import PVForecastDataset, REQUIRED_COLUMNS


def _make_frame(n: int = 20, splits: list[str] | None = None) -> pd.DataFrame:
    if splits is None:
        splits = ["train"] * 14 + ["validation"] * 3 + ["test"] * 3
    return pd.DataFrame({
        "split": (splits * ((n // len(splits)) + 1))[:n],
        "issue_time": pd.date_range("2024-01-01", periods=n, freq="15min"),
        "target_time": pd.date_range("2024-01-01 00:15", periods=n, freq="15min"),
        "horizon_min": [15, 30] * (n // 2) + [15] * (n % 2),
        "target": range(n),
        "csi_target": [0.5] * n,
        "csi_issue": [0.4] * n,
        "p_clear_target": [80.0] * n,
        "is_generation_time": [True] * n,
    })


def test_post_init_validates_columns():
    frame = pd.DataFrame({"a": [1], "b": [2]})
    with pytest.raises(KeyError, match="Missing required columns"):
        PVForecastDataset(frame=frame)


def test_post_init_passes_with_all_columns():
    ds = PVForecastDataset(frame=_make_frame())
    assert len(ds) == 20


def test_split_by_column():
    ds = PVForecastDataset(frame=_make_frame())
    train, val, test = ds.split_by_column(["train"], ["validation"], ["test"])
    assert len(train) == 14
    assert len(val) == 3
    assert len(test) == 3
    assert isinstance(train, PVForecastDataset)


def test_filter_horizons():
    ds = PVForecastDataset(frame=_make_frame())
    filtered = ds.filter_horizons({15})
    assert all(filtered.frame["horizon_min"] == 15)
    assert len(filtered) > 0


def test_filter_horizons_empty_set_returns_all():
    ds = PVForecastDataset(frame=_make_frame())
    filtered = ds.filter_horizons(set())
    assert len(filtered) == len(ds)


def test_filter_issue_hours():
    ds = PVForecastDataset(frame=_make_frame())
    filtered = ds.filter_issue_hours([0])
    assert len(filtered) > 0
    issue_hours = pd.to_datetime(filtered.frame["issue_time"]).dt.hour
    assert all(issue_hours == 0)


def test_filter_issue_hours_empty_returns_all():
    ds = PVForecastDataset(frame=_make_frame())
    filtered = ds.filter_issue_hours([])
    assert len(filtered) == len(ds)


def test_with_frame_preserves_col_names():
    ds = PVForecastDataset(frame=_make_frame(), split_col="split")
    new_ds = ds.with_frame(ds.frame.head(5))
    assert new_ds.split_col == "split"
    assert new_ds.timestamp_col == ds.timestamp_col
    assert len(new_ds) == 5
