"""Shared utilities for dataset builders (day_ahead + ultra_short)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture


def ensure_parent(path: str | Path) -> Path:
    """Create parent directories and return a Path object."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


def flatten_dates(dates_by_class: dict[str, list[str]]) -> set[pd.Timestamp]:
    return {pd.Timestamp(day).normalize() for dates in dates_by_class.values() for day in dates}


def build_test_target_date_contract(
    configured_dates: set[pd.Timestamp],
    actual_dates: set[pd.Timestamp],
) -> dict[str, Any]:
    """Validate and describe the configured versus built test target dates."""
    configured = sorted(pd.Timestamp(date).normalize() for date in configured_dates)
    actual = sorted(pd.Timestamp(date).normalize() for date in actual_dates)
    configured_set = set(configured)
    actual_set = set(actual)
    missing = sorted(configured_set - actual_set)
    unexpected = sorted(actual_set - configured_set)

    contract = {
        "configured_test_dates": [date.strftime("%Y-%m-%d") for date in configured],
        "actual_test_target_dates": [date.strftime("%Y-%m-%d") for date in actual],
        "missing_test_target_dates": [date.strftime("%Y-%m-%d") for date in missing],
        "unexpected_test_target_dates": [date.strftime("%Y-%m-%d") for date in unexpected],
        "configured_test_date_count": len(configured),
        "actual_test_target_date_count": len(actual),
    }
    if missing or unexpected:
        raise ValueError(
            "Test target-date contract failed: "
            f"missing={contract['missing_test_target_dates']}, "
            f"unexpected={contract['unexpected_test_target_dates']}"
        )
    return contract


def valid_pv_dates(
    pv: pd.DataFrame,
    *,
    frequency: str = "1min",
    min_coverage: float = 0.7,
) -> set[pd.Timestamp]:
    """Return dates with sufficient non-missing PV coverage for split selection."""
    if not 0.0 < min_coverage <= 1.0:
        raise ValueError("min_coverage must be in the interval (0, 1]")
    interval = pd.Timedelta(frequency)
    if interval <= pd.Timedelta(0):
        raise ValueError("frequency must be a positive pandas timedelta string")
    expected_records = pd.Timedelta(days=1) / interval
    min_records = math.ceil(float(expected_records) * min_coverage)
    counts = pv.groupby("date")["pv_power_kw"].count()
    return {pd.Timestamp(day).normalize() for day, n in counts.items() if n >= min_records}


def fit_gmm_components(
    fit_data: np.ndarray,
    n_components: int = 3,
    seed: int = 42,
) -> tuple[GaussianMixture | None, dict[str, Any]]:
    meta: dict[str, Any] = {"n_components": n_components, "fit_days": int(len(fit_data))}
    if len(fit_data) < n_components:
        meta["warning"] = "not enough training days for GMM"
        return None, meta

    gmm = GaussianMixture(n_components=n_components, covariance_type="full", random_state=seed, n_init=5)
    gmm.fit(fit_data)
    meta["centers"] = gmm.means_.tolist()
    return gmm, meta


def gmm_soft_labels(
    data: np.ndarray,
    gmm: GaussianMixture | None,
    n_components: int = 3,
) -> np.ndarray:
    n = len(data)
    if gmm is None:
        return np.full((n, n_components), 1.0 / n_components)

    probs = np.full((n, n_components), 1.0 / n_components)
    valid = ~np.isnan(data).any(axis=1)
    if valid.any():
        probs[valid] = gmm.predict_proba(data[valid])

    centers = pd.DataFrame(gmm.means_, columns=["R_cs_daily", "VI_60min"])
    order = centers.sort_values(["R_cs_daily", "VI_60min"], ascending=[False, True]).index.to_list()
    return probs[:, order]
