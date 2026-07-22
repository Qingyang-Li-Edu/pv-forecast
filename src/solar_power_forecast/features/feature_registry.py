"""Feature registry helpers for prebuilt PV feature columns."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    required: bool = True


FEATURE_REGISTRY: dict[str, FeatureSpec] = {}


def resolve_external_feature_columns(
    frame: pd.DataFrame,
    *,
    feature_sets: tuple[str, ...] | list[str] = (),
    explicit_columns: tuple[str, ...] | list[str] = (),
) -> list[str]:
    del feature_sets
    return [column for column in explicit_columns if column in frame.columns]
