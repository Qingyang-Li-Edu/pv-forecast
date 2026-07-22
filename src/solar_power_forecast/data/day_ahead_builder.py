"""Feature dataset builder for the day_ahead / medium_term / short_term scales.

Key differences from the ultra_short builder:
  - No cloud image features
  - Uses observed weather at issue time + extended weather at target time
  - Historical PV daily statistics as features (R_cs_daily*, VI_60min*, daily_energy_kwh*)
  - forecast_horizon_min as a continuous feature
  - Target is direct_csi (not residual)
  - Issue frequency: 2x daily (morning + afternoon)

The same entry point serves day_ahead, medium_term, and short_term scale
configs — they differ only in `time.horizon_minutes` / split settings, not in
feature-engineering logic.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from solar_power_forecast.data.builder_utils import ensure_parent, flatten_dates, fit_gmm_components, gmm_soft_labels, valid_pv_dates
from solar_power_forecast.data.pv_loader import load_pv, load_weather_labels
from solar_power_forecast.data.solar_physics import add_csi, solar_position_and_clear_sky

logger = logging.getLogger(__name__)

DAY_AHEAD_FEATURES = [
    "csi_issue",
    "csi_rollmean_60_at_issue",
    "forecast_horizon_min",
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos",
    "target_solar_elevation",
    "p_clear_target",
    "obs_cloud_cover_issue_hour",
    "obs_shortwave_radiation_issue_hour",
    "obs_temperature_2m_issue_hour",
    "obs_wind_speed_10m_issue_hour",
    "R_cs_daily_yesterday",
    "R_cs_daily_3d_avg_yesterday",
    "VI_60min_yesterday",
    "daily_energy_kwh_yesterday",
    "weather_soft_0",
    "weather_soft_1",
    "weather_soft_2",
]

OPTIONAL_FEATURES = [
    "R_cs_daily_7d_avg_yesterday",
    "obs_diffuse_radiation_issue_hour",
    "obs_direct_normal_irradiance_issue_hour",
    "obs_relative_humidity_2m_issue_hour",
]


def _compute_daily_pv_stats(pv: pd.DataFrame) -> pd.DataFrame:
    """Compute daily PV statistics for historical features."""
    valid_gen = pv["p_clear_kw"] > 0.5
    daily = (
        pv.loc[valid_gen]
        .groupby("date", as_index=False)
        .agg(
            actual_energy_kwh=("pv_power_kw", "sum"),
            clear_energy_kwh=("p_clear_kw", "sum"),
            csi_mean=("csi", "mean"),
            csi_std=("csi", "std"),
        )
    )
    daily["R_cs_daily"] = np.where(
        daily["clear_energy_kwh"] > 1e-6,
        daily["actual_energy_kwh"] / daily["clear_energy_kwh"],
        np.nan,
    )

    csi_delta = pv["csi"].diff(1).abs()
    vi = csi_delta.groupby(pv["date"]).mean().reset_index()
    vi.columns = ["date", "VI_60min"]
    daily = daily.merge(vi, on="date", how="left")
    daily["VI_60min"] = daily["VI_60min"].fillna(0.0)

    daily["date"] = pd.to_datetime(daily["date"])
    daily = daily.sort_values("date").reset_index(drop=True)

    daily["R_cs_daily_3d_avg"] = daily["R_cs_daily"].rolling(3, min_periods=1).mean()
    daily["R_cs_daily_7d_avg"] = daily["R_cs_daily"].rolling(7, min_periods=1).mean()
    daily["daily_energy_kwh"] = daily["actual_energy_kwh"] / 60.0

    return daily


def _fit_gmm(daily: pd.DataFrame, train_dates: set[pd.Timestamp], seed: int):
    train_daily = daily.loc[daily["date"].isin(train_dates)].copy()
    valid = train_daily[["R_cs_daily", "VI_60min"]].notna().all(axis=1)
    fit_data = train_daily.loc[valid, ["R_cs_daily", "VI_60min"]].to_numpy(dtype=np.float64)
    return fit_gmm_components(fit_data, n_components=3, seed=seed)


def _add_gmm_soft_labels(daily: pd.DataFrame, gmm) -> pd.DataFrame:
    out = daily.copy()
    data = out[["R_cs_daily", "VI_60min"]].to_numpy(dtype=np.float64)
    ordered = gmm_soft_labels(data, gmm, n_components=3)
    for k in range(3):
        out[f"weather_soft_{k}"] = ordered[:, k]
    return out


def _load_extended_weather(cfg: dict[str, Any]) -> pd.DataFrame:
    """Load extended hourly weather for target-time features."""
    weather_path = cfg["paths"].get("weather_extended_path")
    if weather_path and Path(weather_path).exists():
        weather = pd.read_csv(weather_path)
        weather["datetime"] = pd.to_datetime(weather["datetime"])
        return weather

    weather_path = cfg["paths"].get("weather_source_path")
    if weather_path and Path(weather_path).exists():
        weather = pd.read_csv(weather_path)
        weather["datetime"] = pd.to_datetime(weather["datetime"])
        return weather

    raise FileNotFoundError("No weather data found. Run `solar-forecast fetch-weather` first.")


def _build_issue_times(pv: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Generate issue times: 2x daily at configured hours."""
    issue_hours = cfg["time"].get("issue_hours_local", [8, 20])
    dates = sorted(pv["date"].unique())

    issue_rows = []
    for date in dates:
        for hour in issue_hours:
            issue_time = pd.Timestamp(date) + pd.Timedelta(hours=hour)
            issue_rows.append({"issue_time": issue_time, "issue_date": pd.Timestamp(date)})

    return pd.DataFrame(issue_rows)


def _attach_issue_features(issues: pd.DataFrame, pv: pd.DataFrame) -> pd.DataFrame:
    """Attach PV state at issue time (causal features)."""
    pv_indexed = pv.set_index("timestamp").sort_index()
    pv_indexed = pv_indexed.loc[~pv_indexed.index.duplicated(keep="first")]

    out = issues.copy()
    for col in ["csi", "csi_rollmean_5", "csi_rollmean_15", "csi_rollmean_60", "csi_rollstd_60", "pv_power_kw", "p_clear_kw"]:
        if col in pv_indexed.columns:
            merged = pd.merge_asof(
                out.sort_values("issue_time"),
                pv_indexed[[col]].reset_index().rename(columns={"timestamp": "issue_time"}),
                on="issue_time",
                direction="backward",
                tolerance=pd.Timedelta("15min"),
            )
            out[col] = merged[col]

    out.rename(columns={"csi": "csi_issue", "pv_power_kw": "issue_power"}, inplace=True)
    out["csi_rollmean_60_at_issue"] = out.get("csi_rollmean_60", pd.Series(np.nan))
    return out


def _build_long_samples(
    issues: pd.DataFrame,
    pv: pd.DataFrame,
    daily_stats: pd.DataFrame,
    weather: pd.DataFrame,
    cfg: dict[str, Any],
) -> pd.DataFrame:
    """Build long-format samples: one row per (issue_time, horizon)."""
    horizon_minutes = cfg["time"]["horizon_minutes"]
    test_dates = flatten_dates(cfg["split"]["test_dates"])

    pv_indexed = pv.set_index("timestamp").sort_index()
    pv_indexed = pv_indexed.loc[~pv_indexed.index.duplicated(keep="first")]

    weather_indexed = weather.set_index("datetime").sort_index()
    weather_indexed = weather_indexed.loc[~weather_indexed.index.duplicated(keep="first")]

    daily_indexed = daily_stats.set_index("date").sort_index()

    frames: list[pd.DataFrame] = []
    for step, horizon in enumerate(horizon_minutes, start=1):
        part = issues.copy()
        part["horizon_step"] = step
        part["horizon_min"] = horizon
        part["forecast_horizon_min"] = horizon
        part["target_time"] = part["issue_time"] + pd.Timedelta(minutes=int(horizon))
        part["target_date"] = part["target_time"].dt.normalize()

        target = pv_indexed.reindex(part["target_time"])
        target.index = part.index
        part["target"] = target["pv_power_kw"].values
        part["csi_target"] = target["csi"].values
        part["p_clear_target"] = target["p_clear_kw"].values
        part["target_solar_elevation"] = target["solar_elevation"].values

        target_hour = part["target_time"].dt.hour + part["target_time"].dt.minute / 60.0
        target_month = part["target_time"].dt.month + part["target_time"].dt.day / 31.0
        part["hour_sin"] = np.sin(2 * np.pi * target_hour / 24.0)
        part["hour_cos"] = np.cos(2 * np.pi * target_hour / 24.0)
        part["month_sin"] = np.sin(2 * np.pi * target_month / 12.0)
        part["month_cos"] = np.cos(2 * np.pi * target_month / 12.0)

        part["is_generation_time"] = part["p_clear_target"] > float(cfg["clear_sky"]["gate_threshold_kw"])

        issue_rounded = part["issue_time"].dt.round("h")
        issue_weather = weather_indexed.reindex(issue_rounded)
        obs_vars = [
            "cloud_cover",
            "shortwave_radiation",
            "temperature_2m",
            "wind_speed_10m",
            "diffuse_radiation",
            "direct_normal_irradiance",
            "relative_humidity_2m",
        ]
        for col in obs_vars:
            if col in weather_indexed.columns:
                part[f"obs_{col}_issue_hour"] = issue_weather[col].values

        yesterday = part["issue_date"] - pd.Timedelta(days=1)
        for col in [
            "R_cs_daily",
            "R_cs_daily_3d_avg",
            "R_cs_daily_7d_avg",
            "VI_60min",
            "daily_energy_kwh",
            "weather_soft_0",
            "weather_soft_1",
            "weather_soft_2",
        ]:
            if col in daily_indexed.columns:
                vals = daily_indexed[col].reindex(yesterday)
                part[col if col.startswith("weather_soft") else f"{col}_yesterday"] = vals.values

        if "weather_class" in pv_indexed.columns:
            target_wc = pv_indexed["weather_class"].reindex(part["target_time"])
            part["weather_class"] = target_wc.values
        else:
            part["weather_class"] = None

        frames.append(part)

    long_df = pd.concat(frames, ignore_index=True)
    long_df = long_df.dropna(subset=["target", "csi_target", "p_clear_target"])

    long_df["split"] = np.select(
        [long_df["target_date"].isin(test_dates)],
        ["test"],
        default="train",
    )

    return long_df


def _add_csi_history_minimal(pv: pd.DataFrame) -> pd.DataFrame:
    """Add minimal CSI history features needed for issue-time state."""
    out = pv.copy().sort_values("timestamp").reset_index(drop=True)
    csi = out["csi"]
    for window in [5, 15, 60]:
        out[f"csi_rollmean_{window}"] = csi.rolling(window, min_periods=window).mean()
    out["csi_rollstd_60"] = csi.rolling(60, min_periods=60).std()
    return out


def build_day_ahead_dataset(cfg: dict[str, Any]) -> dict[str, str]:
    """Build the day_ahead / medium_term / short_term feature dataset from raw PV + weather."""
    seed = int(cfg["project"]["random_seed"])

    pv = load_pv(cfg["paths"]["pv_path"], timestamp_format=cfg["time"].get("pv_timestamp_format"))
    solar = solar_position_and_clear_sky(
        pv["timestamp"],
        latitude=float(cfg["site"]["latitude"]),
        longitude=float(cfg["site"]["longitude"]),
        altitude_m=float(cfg["site"]["altitude_m"]),
        timezone=cfg["project"]["timezone"],
        capacity_kw=float(cfg["site"]["capacity_kw"]),
        model=cfg["clear_sky"]["model"],
    )
    pv = pv.merge(solar, on="timestamp", how="left")
    pv = add_csi(pv, power_col="pv_power_kw", p_clear_col="p_clear_kw", clip_max=float(cfg["clear_sky"]["csi_clip_max"]))
    pv = _add_csi_history_minimal(pv)
    pv["date"] = pv["timestamp"].dt.normalize()

    daily = _compute_daily_pv_stats(pv)

    test_dates = flatten_dates(cfg["split"]["test_dates"])
    valid_dates = valid_pv_dates(pv)
    train_dates = valid_dates - test_dates
    gmm, gmm_meta = _fit_gmm(daily, train_dates, seed)
    daily = _add_gmm_soft_labels(daily, gmm)

    weather = _load_extended_weather(cfg)

    weather_label_path = cfg["paths"].get("weather_label_path")
    if weather_label_path and Path(weather_label_path).exists():
        labels = load_weather_labels(weather_label_path)
        pv = pv.merge(labels[["date", "weather_class"]], on="date", how="left")
    else:
        pv["weather_class"] = None

    issues = _build_issue_times(pv, cfg)
    issues = _attach_issue_features(issues, pv)
    long_df = _build_long_samples(issues, pv, daily, weather, cfg)
    logger.info(
        "Built day-ahead dataset: %d rows (train=%d, test=%d)",
        len(long_df),
        int((long_df["split"] == "train").sum()),
        int((long_df["split"] == "test").sum()),
    )

    dataset_path = ensure_parent(cfg["paths"]["dataset_path"])
    long_df.to_csv(dataset_path, index=False)

    manifest = {
        "rows": int(len(long_df)),
        "train_rows": int((long_df["split"] == "train").sum()),
        "test_rows": int((long_df["split"] == "test").sum()),
        "horizons": sorted(long_df["horizon_min"].unique().tolist()),
        "n_horizons": int(long_df["horizon_min"].nunique()),
        "columns": list(long_df.columns),
        "gmm": gmm_meta,
        "issue_hours": cfg["time"].get("issue_hours_local", [8, 20]),
        "dataset_path": str(dataset_path),
    }
    manifest_path = ensure_parent(
        cfg["paths"].get("feature_manifest_path", str(dataset_path).replace(".csv", "_manifest.json"))
    )
    Path(manifest_path).write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    return {"dataset_path": str(dataset_path), "manifest_path": str(manifest_path)}
