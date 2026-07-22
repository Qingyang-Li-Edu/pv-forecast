"""Tests for evaluation metrics."""

import numpy as np
import pandas as pd
import pytest

from solar_power_forecast.evaluation.metrics_cal import (
    east_china_lambda,
    evaluate_forecast_frame,
    mae,
    mape,
    rmse,
)


def test_mae_perfect():
    actual = np.array([1.0, 2.0, 3.0])
    assert mae(actual, actual) == 0.0


def test_mae_known():
    actual = np.array([1.0, 2.0, 3.0])
    predicted = np.array([2.0, 3.0, 4.0])
    assert mae(actual, predicted) == pytest.approx(1.0)


def test_rmse_perfect():
    actual = np.array([1.0, 2.0, 3.0])
    assert rmse(actual, actual) == 0.0


def test_rmse_known():
    actual = np.array([0.0, 0.0])
    predicted = np.array([3.0, 4.0])
    assert rmse(actual, predicted) == pytest.approx(np.sqrt(12.5))


def test_mape_known():
    actual = np.array([100.0, 200.0])
    predicted = np.array([110.0, 180.0])
    expected = (10.0 / 100.0 + 20.0 / 200.0) / 2.0 * 100.0
    assert mape(actual, predicted) == pytest.approx(expected)


def test_east_china_lambda_perfect():
    actual = np.array([50.0, 60.0])
    assert east_china_lambda(actual, actual, capacity_kw=100.0) == pytest.approx(100.0)


def test_east_china_lambda_known():
    actual = np.array([0.0])
    predicted = np.array([10.0])
    result = east_china_lambda(actual, predicted, capacity_kw=100.0)
    assert result == pytest.approx(90.0)


def test_evaluate_forecast_frame():
    frame = pd.DataFrame({
        "target": [10.0, 20.0, 30.0],
        "pred_power": [12.0, 18.0, 33.0],
        "is_generation_time": [True, True, True],
    })
    result = evaluate_forecast_frame(frame, capacity_kw=100.0)
    assert "mae" in result
    assert "rmse" in result
    assert "east_china_lambda" in result
    assert result["n_rows"] == 3


def test_evaluate_forecast_frame_generation_only():
    frame = pd.DataFrame({
        "target": [10.0, 20.0, 0.0],
        "pred_power": [12.0, 18.0, 5.0],
        "is_generation_time": [True, True, False],
    })
    result = evaluate_forecast_frame(frame, capacity_kw=100.0, generation_only=True)
    assert result["n_rows"] == 2


def test_empty_arrays():
    empty = np.array([])
    assert np.isnan(mae(empty, empty))
    assert np.isnan(rmse(empty, empty))
