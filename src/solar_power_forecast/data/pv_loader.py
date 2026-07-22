"""Raw PV generation log loading."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_pv(path: str | Path, *, freq: str = "1min", timestamp_format: str | None = "%m/%d/%Y %H:%M") -> pd.DataFrame:
    pv = pd.read_csv(path)
    pv["timestamp"] = pd.to_datetime(pv["timestamp"], format=timestamp_format)
    pv = (
        pv.groupby("timestamp", as_index=False)["pv_power_kw"]
        .mean()
        .sort_values("timestamp")
        .reset_index(drop=True)
    )
    full_index = pd.date_range(pv["timestamp"].min(), pv["timestamp"].max(), freq=freq)
    pv = pv.set_index("timestamp")
    pv = pv.loc[~pv.index.duplicated(keep="first")]
    pv = pv.reindex(full_index).rename_axis("timestamp").reset_index()
    pv["date"] = pv["timestamp"].dt.normalize()
    return pv


def load_weather_labels(path: str | Path) -> pd.DataFrame:
    labels = pd.read_csv(path)
    labels["date"] = pd.to_datetime(labels["date"]).dt.normalize()
    return labels
