"""Raw PV generation log loading."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


def load_pv(
    path: str | Path,
    *,
    freq: str = "1min",
    timestamp_format: str | None = "%m/%d/%Y %H:%M",
    capacity_kw: float | None = None,
) -> pd.DataFrame:
    pv = pd.read_csv(path)
    pv["timestamp"] = pd.to_datetime(pv["timestamp"], format=timestamp_format)
    pv["pv_power_kw"] = pd.to_numeric(pv["pv_power_kw"], errors="coerce")
    if "pv_power_kw_observed" not in pv.columns:
        pv["pv_power_kw_observed"] = pv["pv_power_kw"]
    else:
        pv["pv_power_kw_observed"] = pd.to_numeric(pv["pv_power_kw_observed"], errors="coerce")
    if "pv_is_interpolated" not in pv.columns:
        pv["pv_is_interpolated"] = 0
    else:
        pv["pv_is_interpolated"] = pd.to_numeric(pv["pv_is_interpolated"], errors="coerce").fillna(0)
    if "pv_interpolation_gap_minutes" not in pv.columns:
        pv["pv_interpolation_gap_minutes"] = 0
    else:
        pv["pv_interpolation_gap_minutes"] = pd.to_numeric(
            pv["pv_interpolation_gap_minutes"], errors="coerce"
        ).fillna(0)
    pv = (
        pv.groupby("timestamp", as_index=False)
        .agg(
            pv_power_kw=("pv_power_kw", "mean"),
            pv_power_kw_observed=("pv_power_kw_observed", "mean"),
            pv_is_interpolated=("pv_is_interpolated", "max"),
            pv_interpolation_gap_minutes=("pv_interpolation_gap_minutes", "max"),
        )
        .sort_values("timestamp")
        .reset_index(drop=True)
    )
    pv["pv_power_kw"] = pv["pv_power_kw"].clip(lower=0.0)
    if capacity_kw is not None:
        pv["pv_power_kw"] = pv["pv_power_kw"].clip(upper=capacity_kw)
    full_index = pd.date_range(pv["timestamp"].min(), pv["timestamp"].max(), freq=freq)
    pv = pv.set_index("timestamp")
    pv = pv.loc[~pv.index.duplicated(keep="first")]
    pv = pv.reindex(full_index).rename_axis("timestamp").reset_index()
    pv["pv_is_interpolated"] = pv["pv_is_interpolated"].fillna(0).astype("int8")
    pv["pv_interpolation_gap_minutes"] = (
        pv["pv_interpolation_gap_minutes"].fillna(0).astype("int32")
    )
    pv["date"] = pv["timestamp"].dt.normalize()

    gaps = pv["timestamp"].diff()
    expected = pd.Timedelta(freq)
    large_gaps = gaps[gaps > expected * 2]
    if not large_gaps.empty:
        logger.warning(
            "PV time gaps > 2×freq (%s): %d gaps, max=%s",
            freq, len(large_gaps), large_gaps.max(),
        )

    return pv


def load_weather_labels(path: str | Path) -> pd.DataFrame:
    labels = pd.read_csv(path)
    labels["date"] = pd.to_datetime(labels["date"]).dt.normalize()
    return labels
