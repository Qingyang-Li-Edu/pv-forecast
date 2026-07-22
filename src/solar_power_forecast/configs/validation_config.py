"""Validation and evaluation configuration."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ValidationConfig:
    train_splits: tuple[str, ...] = ("train",)
    validation_splits: tuple[str, ...] = ("validation",)
    test_splits: tuple[str, ...] = ("test",)
    metrics: tuple[str, ...] = ("mae", "rmse", "mape")
    generation_only_metrics: bool = True

