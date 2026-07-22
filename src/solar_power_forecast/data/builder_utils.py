"""Shared utilities for dataset builders (day_ahead + ultra_short)."""

from __future__ import annotations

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


def valid_pv_dates(pv: pd.DataFrame, min_records: int = 1000) -> set[pd.Timestamp]:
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
