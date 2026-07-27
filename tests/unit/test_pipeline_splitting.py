"""Tests for pipeline splitting with PVForecastDataset."""

import pandas as pd

from solar_power_forecast.data.data_schema import PVForecastDataset


def _make_dataset(n: int = 100) -> PVForecastDataset:
    splits = ["train"] * 70 + ["validation"] * 15 + ["test"] * 15
    return PVForecastDataset(
        frame=pd.DataFrame({
            "split": (splits * ((n // len(splits)) + 1))[:n],
            "issue_time": pd.date_range("2024-01-01", periods=n, freq="15min"),
            "target_time": pd.date_range("2024-01-01 00:15", periods=n, freq="15min"),
            "horizon_min": [15] * n,
            "target": range(n),
            "csi_target": [0.5] * n,
            "csi_issue": [0.4] * n,
            "p_clear_target": [80.0] * n,
            "is_generation_time": [True] * n,
        })
    )


def test_split_by_column_sizes():
    ds = _make_dataset()
    train, val, test = ds.split_by_column(["train"], ["validation"], ["test"])
    assert len(train) == 70
    assert len(val) == 15
    assert len(test) == 15


def test_split_by_column_no_overlap():
    ds = _make_dataset()
    train, val, test = ds.split_by_column(["train"], ["validation"], ["test"])
    train_idx = set(train.frame.index)
    val_idx = set(val.frame.index)
    test_idx = set(test.frame.index)
    assert train_idx.isdisjoint(val_idx)
    assert train_idx.isdisjoint(test_idx)
    assert val_idx.isdisjoint(test_idx)


def test_split_preserves_columns():
    ds = _make_dataset()
    train, val, test = ds.split_by_column(["train"], ["validation"], ["test"])
    assert set(train.frame.columns) == set(ds.frame.columns)


def test_split_empty_val():
    ds = _make_dataset()
    train, val, test = ds.split_by_column(["train", "validation"], [], ["test"])
    assert len(val) == 0
    assert len(train) == 85
