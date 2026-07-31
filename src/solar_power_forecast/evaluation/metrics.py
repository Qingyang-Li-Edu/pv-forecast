"""Evaluation metrics for PV forecast outputs."""

from __future__ import annotations

import numpy as np
import pandas as pd


def mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.mean(np.abs(actual - predicted))) if len(actual) else float("nan")


def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.sqrt(np.mean((actual - predicted) ** 2))) if len(actual) else float("nan")


def mape(actual: np.ndarray, predicted: np.ndarray) -> float:
    if not len(actual):
        return float("nan")
    denom = np.maximum(np.abs(actual), 1e-6)
    return float(np.mean(np.abs((actual - predicted) / denom)) * 100.0)


def east_china_lambda(actual: np.ndarray, predicted: np.ndarray, *, capacity_kw: float) -> float:
    if not len(actual) or capacity_kw <= 0:
        return float("nan")
    return float((1.0 - rmse(actual, predicted) / capacity_kw) * 100.0)


def evaluate_forecast_frame(
    frame: pd.DataFrame,
    *,
    capacity_kw: float,
    prediction_col: str = "pred_power",
    target_col: str = "target",
    generation_only: bool = True,
) -> dict[str, float]:
    eval_frame = frame
    if generation_only and "is_generation_time" in frame.columns:
        eval_frame = frame.loc[frame["is_generation_time"]].copy()
    actual = eval_frame[target_col].to_numpy(dtype=np.float64)
    predicted = eval_frame[prediction_col].to_numpy(dtype=np.float64)
    return {
        "n_rows": int(len(eval_frame)),
        "mae": mae(actual, predicted),
        "rmse": rmse(actual, predicted),
        "mape": mape(actual, predicted),
        "east_china_lambda": east_china_lambda(actual, predicted, capacity_kw=capacity_kw),
    }


def interval_coverage(frame: pd.DataFrame, *, target_col: str = "target") -> float:
    if frame.empty or {"pred_p10", "pred_p90", target_col} - set(frame.columns):
        return float("nan")
    target = frame[target_col].to_numpy(np.float64)
    lower = frame["pred_p10"].to_numpy(np.float64)
    upper = frame["pred_p90"].to_numpy(np.float64)
    return float(np.mean((target >= lower) & (target <= upper)))


