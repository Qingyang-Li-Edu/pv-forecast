"""Forecast scale profile configuration."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ForecastProfileConfig:
    name: str = "day_ahead"
    freq: str = "15min"
    horizon_minutes: tuple[int, ...] = ()
    prediction_length: int = 0
    issue_frequency_minutes: int | None = None
    description: str = ""


FORECAST_PROFILE_PRESETS: dict[str, ForecastProfileConfig] = {
    "single_point": ForecastProfileConfig(
        name="single_point",
        freq="1min",
        horizon_minutes=(1, 2, 5, 15),
        prediction_length=4,
        description="超短期单点预测",
    ),
    "ultra_short": ForecastProfileConfig(
        name="ultra_short",
        freq="15min",
        horizon_minutes=tuple(range(15, 241, 15)),
        prediction_length=16,
        description="超短期多步预测 (15~240min)",
    ),
    "day_ahead": ForecastProfileConfig(
        name="day_ahead",
        freq="15min",
        horizon_minutes=tuple(range(15, 1441, 15)),
        prediction_length=96,
        issue_frequency_minutes=1440,
        description="日前预测 (24h)",
    ),
    "short_term": ForecastProfileConfig(
        name="short_term",
        freq="15min",
        horizon_minutes=tuple(range(15, 1441, 15)),
        prediction_length=96,
        description="短期预测",
    ),
    "medium_term": ForecastProfileConfig(
        name="medium_term",
        freq="15min",
        horizon_minutes=tuple(range(15, 1441, 15)),
        prediction_length=96,
        description="中期预测",
    ),
}
