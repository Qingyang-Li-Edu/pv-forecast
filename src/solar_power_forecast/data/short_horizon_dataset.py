"""Feature dataset builder for the ultra_short / single_point scales.

Produces residual-CSI features (CSI lag/rolling history, ramp counts, previous-day
GMM weather soft labels) and, when enabled, sky-camera cloud image features
(fisheye-unwrapped sun-ROI + optical-flow dynamics).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from solar_power_forecast.data.dataset_build_utils import (
    ensure_parent,
    flatten_dates,
    fit_gmm_components,
    gmm_soft_labels,
    build_test_target_date_contract,
    valid_pv_dates,
)
from solar_power_forecast.data.cloud_dynamics import add_cloud_dynamics
from solar_power_forecast.data.sky_image_features import (
    image_feature_cache_read_lock,
    validate_image_feature_cache,
    write_image_feature_qa,
)
from solar_power_forecast.data.pv_loader import load_pv, load_weather_labels
from solar_power_forecast.data.pv_imputation import (
    dataset_pv_imputation_summary,
    pv_imputation_provenance,
)

logger = logging.getLogger(__name__)
from solar_power_forecast.data.solar_physics import add_csi, flag_csi_outliers, solar_position_and_clear_sky
from solar_power_forecast.data.missing_values import missing_report
from solar_power_forecast.data.weather_features import attach_causal_issue_weather_lags, load_raw_weather

_CSI_HISTORY_REQUIRED_COLUMNS = [
    "csi_issue",
    "csi_lag_1",
    "csi_lag_2",
    "csi_lag_3",
    "csi_lag_5",
    "csi_lag_10",
    "csi_lag_15",
    "csi_lag_30",
    "csi_lag_60",
    "csi_lag_120",
    "csi_lag_240",
    "csi_delta_1",
    "csi_delta_5",
    "csi_delta_15",
    "csi_delta_30",
    "csi_delta_60",
    "csi_delta2_1",
    "csi_d1_rollmean_5",
    "csi_d1_rollmean_15",
    "csi_d1_rollmean_30",
    "csi_d1_rollstd_5",
    "csi_d1_rollstd_15",
    "csi_d1_rollstd_30",
    "csi_d2_rollmean_15",
    "csi_d2_rollstd_15",
    "csi_rollmean_5",
    "csi_rollmean_15",
    "csi_rollmean_30",
    "csi_rollmean_60",
    "csi_rollstd_15",
    "csi_rollstd_60",
    "csi_roll_std_15",
    "csi_roll_std_30",
    "csi_roll_std_60",
    "ramp_count_15",
    "ramp_count_60",
]


def _minute_of_day(ts: pd.Series) -> pd.Series:
    return ts.dt.hour * 60 + ts.dt.minute


def _select_validation_dates(
    labels: pd.DataFrame,
    pv: pd.DataFrame,
    test_dates: set[pd.Timestamp],
    cfg: dict[str, Any],
) -> dict[str, list[str]]:
    if not cfg["split"].get("use_validation", True):
        return {}
    good_dates = valid_pv_dates(pv)
    if test_dates:
        first_test_date = min(test_dates)
        good_dates = {date for date in good_dates if date < first_test_date}
    strategy = cfg["split"]["validation_strategy"]

    if strategy.get("type") == "last_n_days":
        n = int(strategy["n_days"])
        candidates = sorted(good_dates - test_dates)
        days = [str(pd.Timestamp(day).date()) for day in candidates[-n:]]
        if len(days) < n:
            raise ValueError(f"Not enough valid training days for last_n_days={n}; found {len(days)}.")
        return {"all": days}

    candidates = labels.loc[labels["date"].isin(good_dates) & ~labels["date"].isin(test_dates)].copy()
    chosen: dict[str, list[str]] = {}
    for weather_class in strategy["weather_classes"]:
        sub = candidates.loc[candidates["weather_class"] == weather_class].sort_values(strategy["sort_by"])
        days = [str(pd.Timestamp(day).date()) for day in sub["date"].head(strategy["days_per_class"])]
        if len(days) != strategy["days_per_class"]:
            raise ValueError(f"Not enough validation days for {weather_class}.")
        chosen[weather_class] = days
    return chosen


def _add_split_columns(
    pv: pd.DataFrame,
    labels: pd.DataFrame,
    validation_dates: dict[str, list[str]],
    test_dates: set[pd.Timestamp],
) -> pd.DataFrame:
    validation = flatten_dates(validation_dates)
    labels = labels[["date", "weather_class"]].drop_duplicates("date")
    out = pv.merge(labels, on="date", how="left")
    at_or_after_test_period = pd.Series(False, index=out.index)
    if test_dates:
        at_or_after_test_period = out["date"] >= min(test_dates)
    out["issue_split"] = np.select(
        [out["date"].isin(test_dates), at_or_after_test_period, out["date"].isin(validation)],
        ["test_issue", "excluded_post_test_issue", "validation_issue"],
        default="train_issue",
    )
    return out


def _add_csi_history(pv: pd.DataFrame) -> pd.DataFrame:
    out = pv.copy().sort_values("timestamp").reset_index(drop=True)
    csi = out["csi"]
    required_lags = [1, 2, 3, 5, 10, 15, 30, 60, 120, 240]
    required_deltas = [1, 5, 15, 30, 60]
    level_rollmean = [5, 15, 30, 60]
    level_rollstd = [15, 30, 60]
    d1_roll = [5, 15, 30]

    for lag in required_lags:
        out[f"csi_lag_{lag}"] = csi.shift(lag)
    for lag in required_deltas:
        out[f"csi_delta_{lag}"] = csi - csi.shift(lag)
    out["csi_delta2_1"] = out["csi_delta_1"] - out["csi_delta_1"].shift(1)
    out.loc[out["csi_delta_1"].isna(), "csi_delta2_1"] = 0.0
    for window in level_rollmean:
        out[f"csi_rollmean_{window}"] = csi.rolling(window, min_periods=window).mean()
    for window in level_rollstd:
        out[f"csi_rollstd_{window}"] = csi.rolling(window, min_periods=window).std()
        out[f"csi_roll_std_{window}"] = out[f"csi_rollstd_{window}"]
    for window in d1_roll:
        out[f"csi_d1_rollmean_{window}"] = out["csi_delta_1"].rolling(window, min_periods=max(2, window // 2)).mean()
        out[f"csi_d1_rollstd_{window}"] = out["csi_delta_1"].rolling(window, min_periods=max(2, window // 2)).std()
    out["csi_d2_rollmean_15"] = out["csi_delta2_1"].rolling(15, min_periods=8).mean()
    out["csi_d2_rollstd_15"] = out["csi_delta2_1"].rolling(15, min_periods=8).std()
    out["is_warmup_period"] = out.groupby(out["timestamp"].dt.normalize()).cumcount().lt(15).astype("int8")
    return out


def _season_id(month: pd.Series) -> pd.Series:
    return month.map({12: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1, 6: 2, 7: 2, 8: 2, 9: 3, 10: 3, 11: 3})


def _add_ramp_counts(pv: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    out = pv.copy()
    train = out.loc[out["issue_split"] == "train_issue"].copy()
    train_season = _season_id(train["timestamp"].dt.month)
    thresholds: dict[str, float] = {}
    global_theta = float(train["csi_delta_1"].abs().dropna().quantile(0.90)) if train["csi_delta_1"].notna().any() else 0.1
    for season in range(4):
        vals = train.loc[train_season == season, "csi_delta_1"].abs().dropna()
        thresholds[str(season)] = float(vals.quantile(0.90)) if len(vals) else global_theta
    season = _season_id(out["timestamp"].dt.month).astype("int8")
    theta = season.astype(str).map(thresholds).astype("float64")
    is_ramp = out["csi_delta_1"].abs() > theta
    for window in [15, 60]:
        out[f"ramp_count_{window}"] = is_ramp.rolling(window, min_periods=1).sum().astype("float64")
    return out, thresholds


def _add_weather_soft_features(
    pv: pd.DataFrame,
    seed: int,
    *,
    pv_frequency: str = "1min",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    out = pv.copy()
    valid_dates = valid_pv_dates(out, frequency=pv_frequency)
    observed_dates = {pd.Timestamp(date).normalize() for date in out["date"].dropna().unique()}
    low_coverage_dates = observed_dates - valid_dates
    valid_gen = out["p_clear_kw"] > 0.5
    daily = (
        out.loc[valid_gen & out["date"].isin(valid_dates)]
        .groupby("date", as_index=False)
        .agg(
            actual_sum=("pv_power_kw", "sum"),
            clear_sum=("p_clear_kw", "sum"),
            vi_60min=("csi_rollstd_60", "mean"),
            split=("issue_split", lambda x: x.mode().iloc[0] if not x.mode().empty else "train_issue"),
        )
    )
    daily["R_cs_daily"] = np.where(daily["clear_sum"] > 1e-6, daily["actual_sum"] / daily["clear_sum"], np.nan)
    daily["VI_60min"] = daily["vi_60min"].fillna(0.0)
    fit_daily = daily.loc[(daily["split"] == "train_issue") & daily[["R_cs_daily", "VI_60min"]].notna().all(axis=1)].copy()
    fit_data = fit_daily[["R_cs_daily", "VI_60min"]].to_numpy(dtype=np.float64)
    gmm, meta = fit_gmm_components(fit_data, n_components=3, seed=seed)
    if gmm is not None:
        meta["centers_raw"] = pd.DataFrame(gmm.means_, columns=["R_cs_daily", "VI_60min"]).to_dict(orient="records")
        centers = pd.DataFrame(gmm.means_, columns=["R_cs_daily", "VI_60min"])
        order = centers.sort_values(["R_cs_daily", "VI_60min"], ascending=[False, True]).index.to_list()
        meta["component_order"] = [int(i) for i in order]
    all_data = daily[["R_cs_daily", "VI_60min"]].to_numpy(dtype=np.float64)
    ordered = gmm_soft_labels(all_data, gmm, n_components=3)
    soft_columns = [f"weather_prev_day_soft_{idx}" for idx in range(3)]
    for idx, column in enumerate(soft_columns):
        daily[column] = ordered[:, idx]

    out = out.merge(daily[["date", "R_cs_daily", "VI_60min"]], on="date", how="left")
    previous_day_soft = daily[["date", *soft_columns]].copy()
    previous_day_soft["date"] = previous_day_soft["date"] + pd.Timedelta(days=1)
    out = out.merge(previous_day_soft, on="date", how="left")
    out[soft_columns] = out[soft_columns].fillna(1.0 / 3.0)
    fallback_dates = low_coverage_dates | {
        date + pd.Timedelta(days=1) for date in low_coverage_dates
    }
    if fallback_dates:
        out.loc[out["date"].isin(fallback_dates), soft_columns] = 1.0 / 3.0
    meta["coverage_valid_days"] = len(valid_dates)
    meta["coverage_excluded_days"] = sorted(str(date.date()) for date in low_coverage_dates)
    return out, meta


def _build_long_samples(pv: pd.DataFrame, cfg: dict[str, Any], validation_dates: dict[str, list[str]]) -> pd.DataFrame:
    horizon_minutes = cfg["time"]["horizon_minutes"]
    issue_freq = int(cfg["time"]["issue_frequency_minutes"])
    test_dates = flatten_dates(cfg["split"]["test_dates"])
    validation = flatten_dates(validation_dates)

    lookup = pv.set_index("timestamp")
    lookup = lookup.loc[~lookup.index.duplicated(keep="first")]
    base = pv.loc[_minute_of_day(pv["timestamp"]) % issue_freq == 0].copy()
    base["csi_issue"] = base["csi"]
    base = base.dropna(subset=_CSI_HISTORY_REQUIRED_COLUMNS + ["pv_power_kw", "csi", "p_clear_kw"]).reset_index(drop=True)

    frames: list[pd.DataFrame] = []
    for step, horizon in enumerate(horizon_minutes, start=1):
        part = base.copy()
        part["issue_time"] = part["timestamp"]
        part["issue_date"] = part["date"]
        part["horizon_step"] = step
        part["horizon_min"] = horizon
        part["target_time"] = part["issue_time"] + pd.Timedelta(minutes=int(horizon))
        part["target_date"] = part["target_time"].dt.normalize()
        target = lookup.reindex(part["target_time"])
        target.index = part.index
        part["target"] = target["pv_power_kw"]
        part["is_interpolated_target"] = (
            pd.to_numeric(
                target.get("pv_is_interpolated", pd.Series(0, index=target.index)),
                errors="coerce",
            )
            .fillna(0)
            .astype("int8")
        )
        part["csi_target"] = target["csi"]
        part["p_clear_target"] = target["p_clear_kw"]
        part["target_solar_elevation"] = target["solar_elevation"]
        part["csi_issue"] = part["csi"]
        part["issue_power"] = part["pv_power_kw"]
        part["is_interpolated_issue"] = (
            pd.to_numeric(
                part.get("pv_is_interpolated", pd.Series(0, index=part.index)),
                errors="coerce",
            )
            .fillna(0)
            .astype("int8")
        )
        frames.append(part)

    long_df = pd.concat(frames, ignore_index=True)
    long_df = long_df.dropna(subset=["target", "csi_target", "p_clear_target", "target_solar_elevation"])
    target_hour = long_df["target_time"].dt.hour + long_df["target_time"].dt.minute / 60.0
    target_month = long_df["target_time"].dt.month + long_df["target_time"].dt.day / 31.0
    long_df["hour_sin"] = np.sin(2 * np.pi * target_hour / 24.0)
    long_df["hour_cos"] = np.cos(2 * np.pi * target_hour / 24.0)
    long_df["month_sin"] = np.sin(2 * np.pi * target_month / 12.0)
    long_df["month_cos"] = np.cos(2 * np.pi * target_month / 12.0)
    long_df["is_generation_time"] = long_df["p_clear_target"] > float(cfg["clear_sky"]["gate_threshold_kw"])
    at_or_after_test_period = pd.Series(False, index=long_df.index)
    if test_dates:
        first_test_date = min(test_dates)
        at_or_after_test_period = (long_df["issue_date"] >= first_test_date) | (
            long_df["target_date"] >= first_test_date
        )
    if validation:
        long_df["split"] = np.select(
            [
                long_df["target_date"].isin(test_dates),
                at_or_after_test_period,
                long_df["target_date"].isin(validation),
                long_df["issue_date"].isin(test_dates),
                long_df["issue_date"].isin(validation),
            ],
            ["test", "excluded_post_test", "validation", "excluded_test_issue", "excluded_validation_issue"],
            default="train",
        )
    else:
        long_df["split"] = np.select(
            [
                long_df["target_date"].isin(test_dates),
                at_or_after_test_period,
                long_df["issue_date"].isin(test_dates),
            ],
            ["test", "excluded_post_test", "excluded_test_issue"],
            default="train",
        )
    return long_df


def _attach_cloud_features(samples: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    image_cfg = cfg["image"]
    needed_times = pd.concat(
        [
            samples["issue_time"],
            *(samples["issue_time"] - pd.Timedelta(minutes=int(minutes)) for minutes in image_cfg["dynamic"]["diff_minutes"]),
            samples["issue_time"] - pd.Timedelta(minutes=int(image_cfg["dynamic"]["slope_minutes"])),
        ],
        ignore_index=True,
    ).drop_duplicates()
    feature_path = Path(cfg["paths"]["image_feature_path"])
    index_path_raw = cfg["paths"].get("image_index_path") or image_cfg.get("index_path")
    if not index_path_raw:
        raise RuntimeError(
            "Image index path is required. "
            "Run `solar-forecast extract-image-features <dataset-build-config>` before building a dataset."
        )
    index_path = Path(index_path_raw)
    with image_feature_cache_read_lock(feature_path):
        if not index_path.exists():
            raise FileNotFoundError(
                f"Missing image index: {index_path}. "
                "Run `solar-forecast extract-image-features <dataset-build-config>` before building a dataset."
            )
        image_index = pd.read_csv(index_path)
        image_index["timestamp"] = pd.to_datetime(image_index["timestamp"], format="mixed").astype("datetime64[ns]")
        image_index = image_index.sort_values("timestamp").reset_index(drop=True)
        if "source_timestamp" not in image_index.columns:
            raise RuntimeError(
                f"Image index does not preserve source capture timestamps: {index_path}. "
                "Run `solar-forecast extract-image-features <dataset-build-config>` before building a dataset."
            )
        image_index["source_timestamp"] = pd.to_datetime(image_index["source_timestamp"], format="mixed").astype("datetime64[ns]")
        sample_frequency = image_cfg.get("sample_frequency")
        if sample_frequency:
            # Recompute legacy rounded buckets from the capture time before
            # they can participate in a feature join. A stale feature cache
            # then becomes missing until rebuilt, never future information.
            image_index["timestamp"] = image_index["source_timestamp"].dt.ceil(sample_frequency)
        need_df = pd.DataFrame({"needed_time": pd.to_datetime(needed_times).astype("datetime64[ns]").sort_values().drop_duplicates()})
        matched = pd.merge_asof(
            need_df,
            image_index.sort_values("source_timestamp"),
            left_on="needed_time",
            right_on="source_timestamp",
            direction="backward",
            tolerance=pd.Timedelta(minutes=int(image_cfg["merge_tolerance_minutes"])),
        ).dropna(subset=["source_path"]).drop_duplicates("timestamp")
        images = [(pd.Timestamp(row.timestamp), Path(row.source_path)) for row in matched.itertuples(index=False)]
        if not feature_path.exists():
            raise FileNotFoundError(
                f"Missing image feature cache: {feature_path}. "
                "Run the image feature extraction step first, or set image.enabled: false to skip cloud image features."
            )
        physical_img = pd.read_csv(feature_path)
        physical_img["timestamp"] = pd.to_datetime(physical_img["timestamp"])
        missing_base = [col for col in image_cfg["base_columns"] if col not in physical_img.columns]
        if missing_base:
            raise RuntimeError(
                "Incomplete image feature cache: "
                f"{feature_path} is missing {missing_base}. "
                "Run `solar-forecast extract-image-features <dataset-build-config>` "
                "to rebuild the complete shared cache before building a dataset."
            )
        validate_image_feature_cache(feature_path, image_index, cfg)
        expected_images = {(pd.Timestamp(timestamp), str(path)) for timestamp, path in images}
        cached_images = {
            (pd.Timestamp(row.timestamp), str(row.source_path))
            for row in physical_img[["timestamp", "source_path"]].itertuples(index=False)
        }
        missing_images = expected_images - cached_images
        if missing_images:
            raise RuntimeError(
                "Image feature cache does not match the image index for "
                f"{len(missing_images)} required source image(s). "
                "Run `solar-forecast extract-image-features <dataset-build-config>` "
                "to rebuild the complete shared cache before building a dataset."
            )
        needed_set = {ts for ts, _ in images}
        physical_img = physical_img.loc[physical_img["timestamp"].isin(needed_set)].copy()
    img = add_cloud_dynamics(
        physical_img,
        base_columns=image_cfg["base_columns"],
        diff_minutes=image_cfg["dynamic"]["diff_minutes"],
        slope_minutes=int(image_cfg["dynamic"]["slope_minutes"]),
    )
    dynamic_cols = [f"{col}_diff_{minutes}m" for col in image_cfg["base_columns"] for minutes in image_cfg["dynamic"]["diff_minutes"]]
    dynamic_cols.extend(f"{col}_slope_{int(image_cfg['dynamic']['slope_minutes'])}m" for col in image_cfg["base_columns"])
    keep_cols = [
        "timestamp",
        *image_cfg["base_columns"],
        "sun_region_valid",
        "cloud_flow_dx_mean",
        "cloud_flow_dy_mean",
        "cloud_flow_speed_mean",
        "cloud_flow_toward_sun",
        "cloud_flow_valid",
        *dynamic_cols,
    ]
    existing_keep = [col for col in keep_cols if col in img.columns]
    img = img[existing_keep].sort_values("timestamp")
    out = pd.merge_asof(
        samples.assign(issue_time=pd.to_datetime(samples["issue_time"]).astype("datetime64[ns]")).sort_values("issue_time"),
        img.assign(timestamp=pd.to_datetime(img["timestamp"]).astype("datetime64[ns]")).sort_values("timestamp"),
        left_on="issue_time",
        right_on="timestamp",
        direction="backward",
        tolerance=pd.Timedelta(minutes=int(image_cfg["merge_tolerance_minutes"])),
    )
    out = out.drop(columns=["timestamp_y"], errors="ignore")
    out = out.rename(columns={"timestamp_x": "timestamp"})
    cloud_cols = [col for col in existing_keep if col != "timestamp"]
    for col in cloud_cols:
        out[f"{col}_missing"] = out[col].isna().astype("int8")
        out[col] = out[col].fillna(0.0)
    return out.sort_values(["target_time", "horizon_step", "issue_time"]).reset_index(drop=True)


def build_ultra_short_dataset(cfg: dict[str, Any]) -> dict[str, str]:
    """Build the ultra_short / single_point feature dataset from raw PV + weather (+ optional sky images)."""
    for key in ["source_dir", "cloud_dir", "dataset_dir"]:
        if key in cfg["paths"]:
            Path(cfg["paths"][key]).mkdir(parents=True, exist_ok=True)

    pv_provenance = pv_imputation_provenance(cfg["paths"]["pv_path"])
    pv = load_pv(
        cfg["paths"]["pv_path"],
        freq=cfg["time"]["pv_frequency"],
        timestamp_format=cfg["time"].get("pv_timestamp_format", "%m/%d/%Y %H:%M"),
        capacity_kw=float(cfg["site"]["capacity_kw"]),
    )
    data_cfg = cfg.get("data", {})
    time_cfg = cfg.get("time", {})
    start_date = data_cfg.get("start_date") or time_cfg.get("start")
    if start_date:
        pv = pv[pv["timestamp"] >= pd.Timestamp(start_date)].reset_index(drop=True)
    end_date = data_cfg.get("end_date") or time_cfg.get("end")
    if end_date:
        end_ts = pd.Timestamp(end_date) + pd.Timedelta(days=1)
        pv = pv[pv["timestamp"] < end_ts].reset_index(drop=True)
    labels = load_weather_labels(cfg["paths"]["weather_label_path"])
    test_dates = flatten_dates(cfg["split"]["test_dates"])
    validation_dates = _select_validation_dates(labels, pv, test_dates, cfg)

    pv = _add_split_columns(pv, labels, validation_dates, test_dates)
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
    pv = add_csi(
        pv,
        power_col="pv_power_kw",
        p_clear_col="p_clear_kw",
        clip_max=float(cfg["clear_sky"]["csi_clip_max"]),
        raw_csi_col="csi_raw",
    )
    pv = flag_csi_outliers(
        pv,
        csi_col="csi_raw",
        csi_upper=float(cfg["clear_sky"]["csi_clip_max"]),
    ).drop(columns=["csi_raw"])
    pv = _add_csi_history(pv)
    pv, ramp_thresholds = _add_ramp_counts(pv)
    pv, weather_soft_meta = _add_weather_soft_features(
        pv,
        int(cfg["project"].get("random_seed", 42)),
        pv_frequency=cfg["time"].get("pv_frequency", "1min"),
    )

    long_df = _build_long_samples(pv, cfg, validation_dates)
    raw_weather = load_raw_weather(cfg["paths"]["weather_source_path"])
    long_df = attach_causal_issue_weather_lags(long_df, raw_weather)

    image_enabled = bool(cfg.get("image", {}).get("enabled", True))
    if image_enabled:
        long_df = _attach_cloud_features(long_df, cfg)
    logger.info(
        "Built ultra-short dataset: %d rows, image_features_enabled=%s",
        len(long_df),
        image_enabled,
    )

    missing = missing_report(long_df, label="ultra_short")
    test_date_contract = build_test_target_date_contract(
        test_dates,
        set(long_df.loc[long_df["split"] == "test", "target_date"]),
    )

    dataset_path = ensure_parent(cfg["paths"]["dataset_path"])
    split_path = ensure_parent(cfg["paths"]["split_path"])
    manifest_path = ensure_parent(cfg["paths"]["feature_manifest_path"])
    long_df.to_csv(dataset_path, index=False)
    split_path.write_text(
        json.dumps({"validation": validation_dates, "test": cfg["split"]["test_dates"]}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    manifest = {
        "n_rows": int(len(long_df)),
        "split_counts": {k: int(v) for k, v in long_df["split"].value_counts().to_dict().items()},
        "freq": str(
            cfg["time"].get("forecast_frequency")
            or f"{cfg['time'].get('issue_frequency_minutes', 15)}min"
        ),
        "horizons": [int(value) for value in cfg["time"]["horizon_minutes"]],
        "issue_hours": [int(value) for value in (cfg["time"].get("issue_hours_local") or [])],
        "columns": list(long_df.columns),
        "time_range": {
            "issue_start": str(long_df["issue_time"].min()),
            "issue_end": str(long_df["issue_time"].max()),
            "target_start": str(long_df["target_time"].min()),
            "target_end": str(long_df["target_time"].max()),
        },
        "image_features_enabled": image_enabled,
        "ramp_thresholds_by_season": ramp_thresholds,
        "weather_soft_gmm": weather_soft_meta,
        "pv_imputation": dataset_pv_imputation_summary(
            long_df,
            provenance=pv_provenance,
        ),
        **test_date_contract,
        "missing_report": missing,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    if image_enabled and "qa_dir" in cfg["paths"]:
        physical_img = pd.read_csv(cfg["paths"]["image_feature_path"])
        physical_img["timestamp"] = pd.to_datetime(physical_img["timestamp"])
        qa_paths = write_image_feature_qa(cfg, physical_img, cfg["paths"]["qa_dir"])
        manifest["image_feature_qa"] = qa_paths
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"dataset_path": str(dataset_path), "split_path": str(split_path), "feature_manifest_path": str(manifest_path)}
