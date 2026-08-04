"""Generate weather classification labels from PV + clear-sky data.

Computes daily R_cs (clear-sky ratio) and VI (variability index), then
clusters days into sunny / cloudy / overcast using a 3-component GMM.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from solar_power_forecast.data.dataset_build_utils import fit_gmm_components
from solar_power_forecast.data.pv_loader import load_pv
from solar_power_forecast.data.solar_physics import add_csi, solar_position_and_clear_sky

log = logging.getLogger(__name__)

WEATHER_CLASSES = ["sunny", "cloudy", "overcast"]


def _compute_daily_stats(pv: pd.DataFrame) -> pd.DataFrame:
    """Compute daily R_cs and VI from minute-level PV + clear sky data."""
    valid = pv["p_clear_kw"] > 0.5
    daily = (
        pv.loc[valid]
        .groupby("date", as_index=False)
        .agg(
            actual_energy=("pv_power_kw", "sum"),
            clear_energy=("p_clear_kw", "sum"),
            csi_mean=("csi", "mean"),
            csi_std=("csi", "std"),
        )
    )
    daily["R_cs"] = np.where(
        daily["clear_energy"] > 1e-6,
        daily["actual_energy"] / daily["clear_energy"],
        np.nan,
    )
    daily["KT"] = daily["R_cs"]

    csi_delta = pv["csi"].diff(1).abs()
    vi = csi_delta.groupby(pv["date"]).mean().reset_index()
    vi.columns = ["date", "VI"]
    daily = daily.merge(vi, on="date", how="left")
    daily["VI"] = daily["VI"].fillna(0.0)
    daily["date"] = pd.to_datetime(daily["date"])
    return daily[["date", "R_cs", "VI", "KT"]].dropna(subset=["R_cs"])


def _assign_clusters(daily: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Fit GMM on (R_cs, VI) and assign cluster labels."""
    fit_data = daily[["R_cs", "VI"]].to_numpy(dtype=np.float64)
    gmm, meta = fit_gmm_components(fit_data, n_components=3, seed=seed)

    out = daily.copy()
    if gmm is None:
        out["cluster_id"] = 0
        out["weather_type"] = "unknown"
        out["weather_class"] = "unknown"
        out["centroid_dist"] = np.nan
        return out

    out["cluster_id"] = gmm.predict(fit_data)
    centers = pd.DataFrame(gmm.means_, columns=["R_cs", "VI"])
    order = centers.sort_values(["R_cs", "VI"], ascending=[False, True]).index.to_list()
    label_map = {order[i]: WEATHER_CLASSES[i] for i in range(len(order))}
    out["weather_type"] = out["cluster_id"].map(label_map)
    out["weather_class"] = out["weather_type"]

    centroids = gmm.means_
    dists = np.linalg.norm(fit_data - centroids[out["cluster_id"].values], axis=1)
    out["centroid_dist"] = dists

    return out


def generate_weather_labels(
    cfg: dict,
    *,
    data_root: Path | None = None,
) -> dict:
    """Generate ``weather_labels_auto.csv`` from PV data + pvlib clear sky.

    Returns summary statistics dict.
    """
    if data_root is None:
        data_root = Path.cwd() / "data"

    pv_path = data_root / cfg["output"]["pv"]
    dst = data_root / cfg["output"]["weather_labels"]
    dst.parent.mkdir(parents=True, exist_ok=True)

    site = cfg["site"]
    cs_cfg = cfg.get("clear_sky", {})

    pv = load_pv(pv_path, timestamp_format=None)

    solar = solar_position_and_clear_sky(
        pv["timestamp"],
        latitude=site["latitude"],
        longitude=site["longitude"],
        altitude_m=site["altitude_m"],
        timezone=cfg["project"]["timezone"],
        capacity_kw=site["capacity_kw"],
        model=cs_cfg.get("model", "ineichen"),
    )

    pv = pv.merge(solar[["timestamp", "p_clear_kw"]], on="timestamp", how="left")
    pv = add_csi(pv, power_col="pv_power_kw", p_clear_col="p_clear_kw",
                 clip_max=cs_cfg.get("csi_clip_max", 1.5))

    daily = _compute_daily_stats(pv)
    labels = _assign_clusters(daily, seed=cfg.get("project", {}).get("random_seed", 42))
    labels = labels.sort_values("date").reset_index(drop=True)
    labels.to_csv(dst, index=False)
    log.info("Wrote %d weather labels to %s", len(labels), dst)

    counts = labels["weather_class"].value_counts().to_dict()
    return {
        "days": len(labels),
        "sunny": counts.get("sunny", 0),
        "cloudy": counts.get("cloudy", 0),
        "overcast": counts.get("overcast", 0),
        "path": str(dst),
    }
