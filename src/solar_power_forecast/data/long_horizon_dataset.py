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

import hashlib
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
from solar_power_forecast.data.pv_loader import load_pv, load_weather_labels
from solar_power_forecast.data.pv_imputation import (
    dataset_pv_imputation_summary,
    pv_imputation_provenance,
)
from solar_power_forecast.data.missing_values import missing_report
from solar_power_forecast.data.solar_physics import add_csi, flag_csi_outliers, solar_position_and_clear_sky
from solar_power_forecast.data.weather_download import OPEN_METEO_FORECAST_URL
from solar_power_forecast.data.weather_features import resample_weather_preserving_source_nans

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


def _load_extended_weather(cfg: dict[str, Any], *, interpolate_freq: str | None = "15min") -> pd.DataFrame:
    """Load extended weather for target-time features, interpolated to finer resolution."""
    weather_path = cfg["paths"].get("weather_extended_path")
    if not (weather_path and Path(weather_path).exists()):
        weather_path = cfg["paths"].get("weather_source_path")
    if not (weather_path and Path(weather_path).exists()):
        raise FileNotFoundError("No weather data found. Run `solar-forecast fetch-weather` first.")

    return resample_weather_preserving_source_nans(
        pd.read_csv(weather_path),
        interpolate_freq=interpolate_freq,
    )


def _load_nwp_weather(cfg: dict[str, Any]) -> pd.DataFrame:
    """Load verified valid-time NWP data or optional issued forecast records."""
    nwp_path = cfg["paths"].get("weather_nwp_path")
    if not nwp_path:
        raise FileNotFoundError(
            "NWP weather input is required for day_ahead, short_term, and medium_term datasets. "
            "Run `solar-forecast fetch-nwp <dataset-build-config>` first."
        )
    if not Path(nwp_path).is_file():
        raise FileNotFoundError(
            f"NWP weather input does not exist: {nwp_path}. "
            "Run `solar-forecast fetch-nwp <dataset-build-config>` first."
        )

    source_path = Path(nwp_path)
    weather = pd.read_csv(source_path)
    issued_columns = {
        "issue_time",
        "target_time",
        "forecast_run_time",
        "lead_minutes",
        "model",
    }
    present_issued_columns = issued_columns & set(weather.columns)
    if issued_columns.issubset(weather.columns):
        return _validate_issued_nwp_records(weather, source_path=source_path)
    if "datetime" in weather.columns:
        ambiguous_columns = present_issued_columns - {"model"}
        if ambiguous_columns:
            raise ValueError(
                "NWP input schema is ambiguous: valid-time records contain partial issued-record fields "
                f"{sorted(ambiguous_columns)}"
            )
        return _validate_valid_time_nwp_series(weather, source_path=source_path)
    if present_issued_columns:
        missing_columns = sorted(issued_columns - set(weather.columns))
        raise ValueError(f"NWP issued-record schema is incomplete; missing={missing_columns}")
    raise ValueError(
        "NWP input must contain either valid-time `datetime` records or complete issued forecast records"
    )


def _validate_issued_nwp_records(weather: pd.DataFrame, *, source_path: Path) -> pd.DataFrame:
    """Validate optional issued-NWP records and attach their input contract."""
    required_columns = {
        "issue_time",
        "target_time",
        "forecast_run_time",
        "lead_minutes",
        "model",
        *_NWP_VARS,
    }
    missing_columns = sorted(required_columns - set(weather.columns))
    if missing_columns:
        raise ValueError(
            "NWP temporal contract failed: issued forecast records require "
            f"{sorted(required_columns)}; missing={missing_columns}. "
            "A valid-time-only weather_nwp.csv cannot be used for long-horizon training."
        )

    out = weather.copy()
    for column in ("issue_time", "target_time", "forecast_run_time"):
        out[column] = pd.to_datetime(out[column], errors="raise")
    out["lead_minutes"] = pd.to_numeric(out["lead_minutes"], errors="raise")

    if out[["issue_time", "target_time", "forecast_run_time", "lead_minutes", "model"]].isna().any().any():
        raise ValueError("NWP temporal contract failed: key fields contain missing values")
    if not (out["forecast_run_time"] <= out["issue_time"]).all():
        raise ValueError("NWP temporal contract failed: forecast_run_time must not be after issue_time")
    if not (out["issue_time"] < out["target_time"]).all():
        raise ValueError("NWP temporal contract failed: issue_time must be before target_time")

    calculated_lead = (out["target_time"] - out["forecast_run_time"]).dt.total_seconds() / 60.0
    if not np.isclose(
        out["lead_minutes"].to_numpy(dtype=np.float64),
        calculated_lead.to_numpy(dtype=np.float64),
        rtol=0.0,
        atol=1e-6,
    ).all():
        raise ValueError("NWP temporal contract failed: lead_minutes must equal target_time - forecast_run_time")
    if out.duplicated(["issue_time", "target_time"], keep=False).any():
        raise ValueError("NWP temporal contract failed: duplicate issue_time, target_time records")
    out["_nwp_record_present"] = 1
    out = out.sort_values(["issue_time", "target_time"]).reset_index(drop=True)
    out.attrs[_NWP_INPUT_CONTRACT_ATTR] = {
        "status": "satisfied",
        "record_shape": "issued_forecast_records",
        "join_keys": ["issue_time", "target_time"],
        "source_path": str(source_path),
        "source_sha256": _sha256_file(source_path),
        "required_columns": [
            "issue_time",
            "target_time",
            "forecast_run_time",
            "lead_minutes",
            "model",
            *_NWP_VARS,
        ],
        "record_count": int(len(out)),
        "models": sorted(out["model"].astype(str).drop_duplicates().tolist()),
        "issue_time_range": {
            "start": str(out["issue_time"].min()),
            "end": str(out["issue_time"].max()),
        },
        "target_time_range": {
            "start": str(out["target_time"].min()),
            "end": str(out["target_time"].max()),
        },
        "issued_fields_available": True,
    }
    return out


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
    for col in [
        "csi",
        "csi_rollmean_5",
        "csi_rollmean_15",
        "csi_rollmean_60",
        "csi_rollstd_60",
        "pv_power_kw",
        "p_clear_kw",
        "is_csi_outlier",
        "pv_is_interpolated",
    ]:
        if col in pv_indexed.columns:
            merged = pd.merge_asof(
                out.sort_values("issue_time"),
                pv_indexed[[col]].reset_index().rename(columns={"timestamp": "issue_time"}),
                on="issue_time",
                direction="backward",
                tolerance=pd.Timedelta("15min"),
            )
            out[col] = merged[col]

    # Night-time CSI has no physical ratio meaning.  Its deterministic zero
    # state keeps an evening issue independent of missing night PV readings.
    # Daytime feature values remain untouched, including genuine missing data.
    night_issue = out.get("p_clear_kw", pd.Series(np.nan, index=out.index)).le(0.0)
    for col in ["csi", "csi_rollmean_5", "csi_rollmean_15", "csi_rollmean_60", "csi_rollstd_60"]:
        if col in out.columns:
            out.loc[night_issue, col] = 0.0

    out.rename(
        columns={
            "csi": "csi_issue",
            "pv_power_kw": "issue_power",
            "pv_is_interpolated": "is_interpolated_issue",
        },
        inplace=True,
    )
    issue_interpolated = out.get(
        "is_interpolated_issue",
        pd.Series(0, index=out.index, dtype="int8"),
    )
    out["is_interpolated_issue"] = (
        pd.to_numeric(issue_interpolated, errors="coerce")
        .fillna(0)
        .astype("int8")
    )
    out["csi_rollmean_60_at_issue"] = out.get("csi_rollmean_60", pd.Series(np.nan))
    return out


_NWP_VARS = [
    "shortwave_radiation",
    "direct_radiation",
    "diffuse_radiation",
    "direct_normal_irradiance",
    "temperature_2m",
    "cloud_cover",
    "cloud_cover_low",
    "cloud_cover_mid",
    "cloud_cover_high",
    "wind_speed_10m",
    "relative_humidity_2m",
]

_NWP_INPUT_CONTRACT_ATTR = "nwp_input_contract"
_HISTORICAL_FORECAST_SOURCE = "historical_forecast"
_HISTORICAL_FORECAST_MODEL = "ecmwf_ifs"


def _sha256_file(path: str | Path) -> str:
    """Return a stable content hash for an NWP input artifact."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_valid_time_nwp_metadata(source_path: Path) -> tuple[dict[str, Any], Path]:
    """Read the provenance sidecar required for valid-time NWP input."""
    metadata_path = source_path.with_suffix(".meta.json")
    if not metadata_path.is_file():
        raise ValueError(f"NWP valid-time metadata is missing: {metadata_path}")
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"NWP valid-time metadata cannot be read: {exc}") from exc
    if not isinstance(metadata, dict):
        raise ValueError("NWP valid-time metadata must be a JSON object")

    if metadata.get("source") != _HISTORICAL_FORECAST_SOURCE:
        raise ValueError(
            "NWP valid-time metadata source must be "
            f"{_HISTORICAL_FORECAST_SOURCE!r}; got={metadata.get('source')!r}"
        )
    if metadata.get("api_url") != OPEN_METEO_FORECAST_URL:
        raise ValueError(
            "NWP valid-time metadata api_url must be "
            f"{OPEN_METEO_FORECAST_URL!r}; got={metadata.get('api_url')!r}"
        )
    if metadata.get("model") != _HISTORICAL_FORECAST_MODEL:
        raise ValueError(
            "NWP valid-time metadata model must be "
            f"{_HISTORICAL_FORECAST_MODEL!r}; got={metadata.get('model')!r}"
        )
    temporal = metadata.get("temporal_availability")
    if not isinstance(temporal, dict) or temporal.get("record_shape") != "valid_time_series":
        raise ValueError("NWP valid-time metadata must declare record_shape=valid_time_series")
    return metadata, metadata_path


def _validate_valid_time_nwp_series(weather: pd.DataFrame, *, source_path: Path) -> pd.DataFrame:
    """Validate the accepted Historical Forecast API valid-time input."""
    required_columns = {"datetime", *_NWP_VARS}
    missing_columns = sorted(required_columns - set(weather.columns))
    if missing_columns:
        raise ValueError(f"NWP valid-time schema is missing columns={missing_columns}")

    metadata, metadata_path = _load_valid_time_nwp_metadata(source_path)
    raw = weather.loc[:, ["datetime", *_NWP_VARS]].copy()
    raw["datetime"] = pd.to_datetime(raw["datetime"], errors="coerce")
    if raw["datetime"].isna().any():
        raise ValueError("NWP valid-time datetime contains invalid or missing values")
    if raw["datetime"].duplicated().any():
        raise ValueError("NWP valid-time input contains duplicate datetime values")
    if not raw["datetime"].is_monotonic_increasing:
        raise ValueError("NWP valid-time datetime values must be strictly increasing")

    metadata_rows = metadata.get("rows")
    if metadata_rows is not None and int(metadata_rows) != len(raw):
        raise ValueError(
            "NWP valid-time metadata rows does not match CSV rows: "
            f"metadata={metadata_rows}, csv={len(raw)}"
        )

    out = resample_weather_preserving_source_nans(raw, interpolate_freq="15min")
    out["_nwp_record_present"] = 1
    out.attrs[_NWP_INPUT_CONTRACT_ATTR] = {
        "status": "accepted",
        "record_shape": "valid_time_series",
        "join_keys": ["target_time"],
        "source_path": str(source_path),
        "source_sha256": _sha256_file(source_path),
        "metadata_path": str(metadata_path),
        "metadata_sha256": _sha256_file(metadata_path),
        "source": metadata["source"],
        "api_url": metadata["api_url"],
        "model": metadata["model"],
        "required_columns": ["datetime", *_NWP_VARS],
        "raw_record_count": int(len(raw)),
        "record_count": int(len(out)),
        "resample_frequency": "15min",
        "target_time_range": {
            "start": str(out["datetime"].min()),
            "end": str(out["datetime"].max()),
        },
        "issued_fields_available": False,
    }
    return out


def _nwp_input_contract_metadata(
    nwp_weather: pd.DataFrame,
    *,
    source_path: str | Path,
) -> dict[str, Any]:
    """Return the NWP input contract consumed by a long-horizon dataset."""
    contract = nwp_weather.attrs.get(_NWP_INPUT_CONTRACT_ATTR)
    if isinstance(contract, dict):
        return dict(contract)

    # Backward-compatible fallback for callers that construct issued records
    # directly in memory, such as focused builder tests.
    return {
        "status": "satisfied",
        "record_shape": "issued_forecast_records",
        "join_keys": ["issue_time", "target_time"],
        "source_path": str(source_path),
        "source_sha256": _sha256_file(source_path),
        "required_columns": [
            "issue_time",
            "target_time",
            "forecast_run_time",
            "lead_minutes",
            "model",
        ],
        "record_count": int(len(nwp_weather)),
        "models": sorted(nwp_weather["model"].astype(str).drop_duplicates().tolist()),
        "issue_time_range": {
            "start": str(nwp_weather["issue_time"].min()),
            "end": str(nwp_weather["issue_time"].max()),
        },
        "target_time_range": {
            "start": str(nwp_weather["target_time"].min()),
            "end": str(nwp_weather["target_time"].max()),
        },
        "issued_fields_available": True,
    }


def _nwp_temporal_contract_metadata(
    nwp_weather: pd.DataFrame,
    *,
    source_path: str | Path,
) -> dict[str, Any]:
    """Compatibility alias for consumers migrating to nwp_input_contract."""
    return _nwp_input_contract_metadata(nwp_weather, source_path=source_path)


def _build_long_samples(
    issues: pd.DataFrame,
    pv: pd.DataFrame,
    daily_stats: pd.DataFrame,
    weather: pd.DataFrame,
    cfg: dict[str, Any],
    validation_dates: set[pd.Timestamp],
    nwp_weather: pd.DataFrame,
) -> pd.DataFrame:
    """Build long-format samples: one row per (issue_time, horizon).

    nwp_weather : optional NWP forecast DataFrame (same schema as weather).
      When provided, nwp_{var} columns are attached using target_time lookup.
    """
    horizon_minutes = cfg["time"]["horizon_minutes"]
    test_dates = flatten_dates(cfg["split"]["test_dates"])

    pv_indexed = pv.set_index("timestamp").sort_index()
    pv_indexed = pv_indexed.loc[~pv_indexed.index.duplicated(keep="first")]

    weather_indexed = weather.set_index("datetime").sort_index()
    weather_indexed = weather_indexed.loc[~weather_indexed.index.duplicated(keep="first")]

    nwp_contract = nwp_weather.attrs.get(_NWP_INPUT_CONTRACT_ATTR)
    nwp_record_shape = (
        str(nwp_contract.get("record_shape"))
        if isinstance(nwp_contract, dict)
        else (
            "valid_time_series"
            if "datetime" in nwp_weather.columns
            else "issued_forecast_records"
        )
    )
    if nwp_record_shape == "valid_time_series":
        nwp_indexed = nwp_weather.set_index("datetime").sort_index()
    elif nwp_record_shape == "issued_forecast_records":
        nwp_indexed = nwp_weather.set_index(["issue_time", "target_time"]).sort_index()
    else:
        raise ValueError(f"Unsupported NWP record shape: {nwp_record_shape}")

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
        part["is_interpolated_target"] = (
            pd.to_numeric(
                target.get("pv_is_interpolated", pd.Series(0, index=target.index)),
                errors="coerce",
            )
            .fillna(0)
            .astype("int8")
            .values
        )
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

        issue_rounded = part["issue_time"].dt.round("15min")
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

        if nwp_record_shape == "valid_time_series":
            target_nwp = nwp_indexed.reindex(part["target_time"])
            part["_nwp_record_present"] = target_nwp.get(
                "_nwp_record_present",
                pd.Series(0, index=target_nwp.index),
            ).fillna(0).to_numpy(dtype=np.int8)
        else:
            nwp_keys = pd.MultiIndex.from_frame(part[["issue_time", "target_time"]])
            target_nwp = nwp_indexed.reindex(nwp_keys)
            if target_nwp["model"].isna().any():
                missing_count = int(target_nwp["model"].isna().sum())
                raise ValueError(
                    "NWP temporal contract failed: missing issued forecast rows "
                    f"for issue_time, target_time keys={missing_count}"
                )
        for col in _NWP_VARS:
            part[f"nwp_{col}"] = target_nwp[col].values
        if nwp_record_shape == "issued_forecast_records":
            part["nwp_forecast_run_time"] = target_nwp["forecast_run_time"].values
            part["nwp_lead_minutes"] = target_nwp["lead_minutes"].values
            part["nwp_model"] = target_nwp["model"].values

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
    if nwp_record_shape == "valid_time_series":
        long_df = long_df.loc[long_df["_nwp_record_present"].eq(1)].copy()
        long_df = long_df.drop(columns=["_nwp_record_present"])
    long_df = long_df.dropna(
        subset=[
            "target",
            "csi_target",
            "p_clear_target",
            "csi_issue",
            "csi_rollmean_60_at_issue",
        ]
    )
    for idx in range(3):
        column = f"weather_soft_{idx}"
        if column in long_df:
            long_df[column] = long_df[column].fillna(1.0 / 3.0)
        else:
            long_df[column] = 1.0 / 3.0

    obs_cols = [c for c in long_df.columns if c.startswith("obs_")]
    if obs_cols:
        n_total = len(long_df)
        n_any_nan = int(long_df[obs_cols].isna().any(axis=1).sum())
        if n_any_nan > 0:
            logger.warning(
                "Day-ahead obs weather NaN: %d / %d samples (%.1f%%)",
                n_any_nan, n_total, 100.0 * n_any_nan / max(n_total, 1),
            )

    at_or_after_test_period = pd.Series(False, index=long_df.index)
    if test_dates:
        first_test_date = min(test_dates)
        at_or_after_test_period = (long_df["issue_date"] >= first_test_date) | (
            long_df["target_date"] >= first_test_date
        )
    long_df["split"] = np.select(
        [
            long_df["target_date"].isin(test_dates),
            at_or_after_test_period,
            long_df["target_date"].isin(validation_dates),
            long_df["issue_date"].isin(test_dates),
            long_df["issue_date"].isin(validation_dates),
        ],
        ["test", "excluded_post_test", "validation", "excluded_test_issue", "excluded_validation_issue"],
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


def _limit_pv_to_configured_time_window(pv: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Restrict long-horizon inputs to the inclusive dataset date window."""
    time_cfg = cfg["time"]
    start_raw = time_cfg.get("start")
    end_raw = time_cfg.get("end")
    if not start_raw and not end_raw:
        return pv

    out = pv.copy()
    if start_raw:
        out = out.loc[out["timestamp"] >= pd.Timestamp(start_raw)]
    if end_raw:
        end_exclusive = pd.Timestamp(end_raw).normalize() + pd.Timedelta(days=1)
        out = out.loc[out["timestamp"] < end_exclusive]
    if out.empty:
        raise ValueError("No PV rows remain inside the configured time.start/time.end window")
    return out.reset_index(drop=True)


def _select_validation_dates(
    valid_dates: set[pd.Timestamp],
    test_dates: set[pd.Timestamp],
    cfg: dict[str, Any],
) -> set[pd.Timestamp]:
    strategy = cfg.get("split", {}).get("validation_strategy") or {}
    if not strategy:
        return set()
    if strategy.get("type") != "last_n_days":
        raise ValueError(f"Unsupported long-horizon validation strategy: {strategy.get('type')}")
    n_days = int(strategy.get("n_days", 0))
    if n_days <= 0:
        return set()
    first_test_date = min(test_dates) if test_dates else None
    candidates = sorted(date for date in valid_dates if first_test_date is None or date < first_test_date)
    if len(candidates) < n_days:
        raise ValueError(f"Not enough valid training days for last_n_days={n_days}; found {len(candidates)}.")
    return set(candidates[-n_days:])


def build_day_ahead_dataset(cfg: dict[str, Any]) -> dict[str, str]:
    """Build the day_ahead / medium_term / short_term feature dataset from raw PV + weather."""
    seed = int(cfg["project"]["random_seed"])

    pv_provenance = pv_imputation_provenance(cfg["paths"]["pv_path"])
    pv = load_pv(
        cfg["paths"]["pv_path"],
        freq=cfg["time"].get("pv_frequency", "1min"),
        timestamp_format=cfg["time"].get("pv_timestamp_format"),
        capacity_kw=float(cfg["site"]["capacity_kw"]),
    )
    pv = _limit_pv_to_configured_time_window(pv, cfg)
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
    pv = _add_csi_history_minimal(pv)
    pv["date"] = pv["timestamp"].dt.normalize()

    daily = _compute_daily_pv_stats(pv)

    test_dates = flatten_dates(cfg["split"]["test_dates"])
    valid_dates = valid_pv_dates(pv, frequency=cfg["time"].get("pv_frequency", "1min"))
    validation_dates = _select_validation_dates(valid_dates, test_dates, cfg)
    first_test_date = min(test_dates) if test_dates else None
    train_dates = {
        date for date in valid_dates if (first_test_date is None or date < first_test_date) and date not in validation_dates
    }
    gmm, gmm_meta = _fit_gmm(daily, train_dates, seed)
    daily = _add_gmm_soft_labels(daily, gmm)

    weather = _load_extended_weather(cfg)

    nwp_weather = _load_nwp_weather(cfg)

    weather_label_path = cfg["paths"].get("weather_label_path")
    if weather_label_path and Path(weather_label_path).exists():
        labels = load_weather_labels(weather_label_path)
        pv = pv.merge(labels[["date", "weather_class"]], on="date", how="left")
    else:
        pv["weather_class"] = None

    issues = _build_issue_times(pv, cfg)
    issues = _attach_issue_features(issues, pv)
    long_df = _build_long_samples(
        issues,
        pv,
        daily,
        weather,
        cfg,
        validation_dates=validation_dates,
        nwp_weather=nwp_weather,
    )
    actual_validation_dates = sorted(
        str(date.date())
        for date in long_df.loc[long_df["split"] == "validation", "target_date"].drop_duplicates()
    )
    split_counts = {key: int(value) for key, value in long_df["split"].value_counts().to_dict().items()}
    test_date_contract = build_test_target_date_contract(
        test_dates,
        set(long_df.loc[long_df["split"] == "test", "target_date"]),
    )
    logger.info(
        "Built day-ahead dataset: %d rows (train=%d, validation=%d, test=%d)",
        len(long_df),
        split_counts.get("train", 0),
        split_counts.get("validation", 0),
        split_counts.get("test", 0),
    )

    missing = missing_report(long_df, label="day_ahead")

    dataset_path = ensure_parent(cfg["paths"]["dataset_path"])
    long_df.to_csv(dataset_path, index=False)

    manifest = {
        "rows": int(len(long_df)),
        "train_rows": split_counts.get("train", 0),
        "validation_rows": split_counts.get("validation", 0),
        "test_rows": split_counts.get("test", 0),
        "split_counts": split_counts,
        "freq": str(
            cfg["time"].get("forecast_frequency")
            or f"{cfg['time'].get('issue_frequency_minutes', 15)}min"
        ),
        "horizons": [int(value) for value in cfg["time"]["horizon_minutes"]],
        "n_horizons": int(long_df["horizon_min"].nunique()),
        "columns": list(long_df.columns),
        "time_range": {
            "issue_start": str(long_df["issue_time"].min()),
            "issue_end": str(long_df["issue_time"].max()),
            "target_start": str(long_df["target_time"].min()),
            "target_end": str(long_df["target_time"].max()),
        },
        "gmm": gmm_meta,
        "issue_hours": [int(value) for value in (cfg["time"].get("issue_hours_local") or [])],
        "validation_dates": actual_validation_dates,
        **test_date_contract,
        "dataset_path": str(dataset_path),
        "nwp_input_contract": _nwp_input_contract_metadata(
            nwp_weather,
            source_path=cfg["paths"]["weather_nwp_path"],
        ),
        "pv_imputation": dataset_pv_imputation_summary(
            long_df,
            provenance=pv_provenance,
        ),
        "missing_report": missing,
    }
    manifest_path = ensure_parent(
        cfg["paths"].get("feature_manifest_path", str(dataset_path).replace(".csv", "_manifest.json"))
    )
    Path(manifest_path).write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    return {"dataset_path": str(dataset_path), "manifest_path": str(manifest_path)}
