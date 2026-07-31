from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from solar_power_forecast.configs import DatasetBuildConfig
from solar_power_forecast.data import build_day_ahead_dataset, build_ultra_short_dataset
from solar_power_forecast.data.long_horizon_dataset import (
    DAY_AHEAD_FEATURES,
    OPTIONAL_FEATURES,
    _NWP_VARS,
    _build_long_samples,
    _load_nwp_weather,
    _select_validation_dates,
)
from solar_power_forecast.data.short_horizon_dataset import (
    _CSI_HISTORY_REQUIRED_COLUMNS,
    _add_split_columns as _add_ultra_short_split_columns,
    _add_weather_soft_features,
    _build_long_samples as _build_ultra_short_long_samples,
    _select_validation_dates as _select_ultra_short_validation_dates,
)
from solar_power_forecast.data.weather_download import (
    OPEN_METEO_FORECAST_URL,
    fetch_open_meteo_archive,
    fetch_open_meteo_nwp,
)
from solar_power_forecast.data.weather_features import load_raw_weather

from tests.fixtures.synthetic import (
    N_DAYS,
    base_site_and_time_cfg,
)

ROOT = Path(__file__).resolve().parents[2]
REQUIRED_COLUMNS = {
    "split",
    "issue_time",
    "target_time",
    "horizon_min",
    "target",
    "csi_target",
    "csi_issue",
    "p_clear_target",
    "is_generation_time",
}

ULTRA_SHORT_TRAINING_CONFIGS = [
    ROOT / "configs" / "hangyan_single_point.yaml",
    ROOT / "configs" / "stanford_single_point.yaml",
    ROOT / "configs" / "hangyan_ultra_short.yaml",
    ROOT / "configs" / "stanford_ultra_short.yaml",
]
PREVIOUS_DAY_WEATHER_SOFT_COLUMNS = {
    "weather_prev_day_soft_0",
    "weather_prev_day_soft_1",
    "weather_prev_day_soft_2",
}


def _configured_ultra_short_training_features() -> dict[Path, tuple[str, ...]]:
    features_by_config: dict[Path, tuple[str, ...]] = {}
    for config_path in ULTRA_SHORT_TRAINING_CONFIGS:
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        features_by_config[config_path] = tuple(
            feature
            for feature in config["model"]["features"]
            if feature.startswith("csi_") or feature.startswith("ramp_count_")
        )
    return features_by_config


ULTRA_SHORT_TRAINING_FEATURES_BY_CONFIG = _configured_ultra_short_training_features()
ULTRA_SHORT_CSI_TRAINING_FEATURES = tuple(
    sorted(
        {
            feature
            for features in ULTRA_SHORT_TRAINING_FEATURES_BY_CONFIG.values()
            for feature in features
            if feature.startswith("csi_")
        }
    )
)
ULTRA_SHORT_RAMP_TRAINING_FEATURES = tuple(
    sorted(
        {
            feature
            for features in ULTRA_SHORT_TRAINING_FEATURES_BY_CONFIG.values()
            for feature in features
            if feature.startswith("ramp_count_")
        }
    )
)


def _minimal_long_horizon_inputs(
    issues: pd.DataFrame,
    *,
    horizon_minutes: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    target_times = pd.to_datetime(issues["issue_time"]) + pd.Timedelta(minutes=horizon_minutes)
    pv = pd.DataFrame(
        {
            "timestamp": target_times,
            "pv_power_kw": [10.0] * len(issues),
            "csi": [0.8] * len(issues),
            "p_clear_kw": [12.0] * len(issues),
            "solar_elevation": [30.0] * len(issues),
        }
    )
    weather = pd.DataFrame({"datetime": pd.to_datetime(issues["issue_time"]).dt.round("15min")})
    nwp_weather = pd.DataFrame(
        {
            "issue_time": pd.to_datetime(issues["issue_time"]),
            "target_time": target_times,
            "forecast_run_time": pd.to_datetime(issues["issue_time"]),
            "lead_minutes": horizon_minutes,
            "model": "synthetic_issued_nwp",
        }
    )
    for column in _NWP_VARS:
        nwp_weather[column] = 1.0
    daily_stats = pd.DataFrame({"date": pd.to_datetime(issues["issue_date"]) - pd.Timedelta(days=1)})
    cfg = {
        "time": {"horizon_minutes": [horizon_minutes]},
        "split": {"test_dates": {"all": ["2026-01-04"]}},
        "clear_sky": {"gate_threshold_kw": 0.5},
    }
    return pv, daily_stats, weather, nwp_weather, cfg


def _write_synthetic_issued_nwp_csv(
    path: Path,
    *,
    weather_path: Path,
    cfg: dict,
) -> None:
    source = pd.read_csv(weather_path)
    source["datetime"] = pd.to_datetime(source["datetime"])
    source = source.set_index("datetime")

    time_cfg = cfg["time"]
    start = pd.Timestamp(time_cfg.get("start") or source.index.min()).normalize()
    end = pd.Timestamp(time_cfg.get("end") or source.index.max()).normalize()
    issue_hours = time_cfg.get("issue_hours_local", [8, 20])
    issue_times = pd.DatetimeIndex(
        [
            date + pd.Timedelta(hours=int(hour))
            for date in pd.date_range(start, end, freq="1D")
            for hour in issue_hours
        ]
    )
    horizon_minutes = [int(value) for value in time_cfg["horizon_minutes"]]
    records = pd.DataFrame(
        {
            "issue_time": issue_times.repeat(len(horizon_minutes)),
            "target_time": [
                issue_time + pd.Timedelta(minutes=horizon)
                for issue_time in issue_times
                for horizon in horizon_minutes
            ],
        }
    )
    records["forecast_run_time"] = records["issue_time"]
    records["lead_minutes"] = (
        records["target_time"] - records["forecast_run_time"]
    ).dt.total_seconds() / 60.0
    records["model"] = "synthetic_issued_nwp"

    target_weather = source.reindex(records["target_time"].dt.floor("h"))
    for column in _NWP_VARS:
        records[column] = target_weather[column].to_numpy()
    records.to_csv(path, index=False)


def _configure_synthetic_issued_nwp(
    cfg: dict,
    *,
    tmp_path: Path,
    weather_path: Path,
) -> Path:
    nwp_path = tmp_path / "weather_nwp.csv"
    _write_synthetic_issued_nwp_csv(nwp_path, weather_path=weather_path, cfg=cfg)
    cfg["paths"]["weather_nwp_path"] = str(nwp_path)
    return nwp_path


def _nwp_loader_cfg(path: Path) -> dict:
    return {"paths": {"weather_nwp_path": str(path)}}


def _valid_time_nwp_frame() -> pd.DataFrame:
    valid_time_only = pd.DataFrame(
        {"datetime": pd.date_range("2026-01-02 09:00", periods=2, freq="1h")}
    )
    for column in _NWP_VARS:
        valid_time_only[column] = 1.0
    return valid_time_only


def _write_historical_forecast_metadata(
    nwp_path: Path,
    *,
    frame: pd.DataFrame,
    updates: dict | None = None,
) -> None:
    metadata = {
        "source": "historical_forecast",
        "api_url": OPEN_METEO_FORECAST_URL,
        "model": "ecmwf_ifs",
        "hourly_variables": list(_NWP_VARS),
        "rows": len(frame),
        "temporal_availability": {
            "record_shape": "valid_time_series",
            "source_identity": "independent_historical_forecast_api_request",
            "byte_equality_with_weather_obs": "allowed_not_leakage_evidence",
        },
    }
    if updates:
        metadata.update(updates)
    nwp_path.with_suffix(".meta.json").write_text(
        json.dumps(metadata),
        encoding="utf-8",
    )


def test_load_nwp_weather_accepts_valid_time_historical_forecast_records(tmp_path: Path) -> None:
    nwp_path = tmp_path / "weather_nwp.csv"
    valid_time = _valid_time_nwp_frame()
    valid_time["shortwave_radiation"] = [101.0, 202.0]
    valid_time.to_csv(nwp_path, index=False)
    _write_historical_forecast_metadata(nwp_path, frame=valid_time)

    loaded = _load_nwp_weather(_nwp_loader_cfg(nwp_path))

    loaded_by_time = loaded.set_index("datetime")
    assert set(valid_time["datetime"]).issubset(loaded_by_time.index)
    assert loaded_by_time.loc[valid_time["datetime"], "shortwave_radiation"].tolist() == [101.0, 202.0]


@pytest.mark.parametrize(
    ("updates", "error"),
    [
        ({"source": "historical_weather"}, "source"),
        ({"api_url": "https://archive-api.open-meteo.com/v1/archive"}, "api_url"),
        ({"model": "gfs_seamless"}, "model"),
    ],
)
def test_load_nwp_weather_rejects_invalid_valid_time_metadata(
    tmp_path: Path,
    updates: dict,
    error: str,
) -> None:
    nwp_path = tmp_path / "weather_nwp.csv"
    valid_time = _valid_time_nwp_frame()
    valid_time.to_csv(nwp_path, index=False)
    _write_historical_forecast_metadata(nwp_path, frame=valid_time, updates=updates)

    with pytest.raises(ValueError, match=error):
        _load_nwp_weather(_nwp_loader_cfg(nwp_path))


def test_load_nwp_weather_rejects_valid_time_records_without_metadata(tmp_path: Path) -> None:
    nwp_path = tmp_path / "weather_nwp.csv"
    _valid_time_nwp_frame().to_csv(nwp_path, index=False)

    with pytest.raises(ValueError, match="metadata"):
        _load_nwp_weather(_nwp_loader_cfg(nwp_path))


def test_load_nwp_weather_rejects_duplicate_valid_time_records(tmp_path: Path) -> None:
    nwp_path = tmp_path / "weather_nwp.csv"
    valid_time = _valid_time_nwp_frame()
    duplicated = pd.concat([valid_time, valid_time.iloc[[0]]], ignore_index=True)
    duplicated.to_csv(nwp_path, index=False)
    _write_historical_forecast_metadata(nwp_path, frame=duplicated)

    with pytest.raises(ValueError, match="(?i)duplicate.*datetime"):
        _load_nwp_weather(_nwp_loader_cfg(nwp_path))


def test_load_nwp_weather_rejects_missing_valid_time_nwp_field(tmp_path: Path) -> None:
    nwp_path = tmp_path / "weather_nwp.csv"
    valid_time = _valid_time_nwp_frame().drop(columns=["direct_radiation"])
    valid_time.to_csv(nwp_path, index=False)
    _write_historical_forecast_metadata(nwp_path, frame=valid_time)

    with pytest.raises(ValueError, match="direct_radiation"):
        _load_nwp_weather(_nwp_loader_cfg(nwp_path))


@pytest.mark.parametrize(
    ("mutation", "error"),
    [
        (
            lambda frame: frame.assign(
                forecast_run_time=pd.to_datetime(frame["issue_time"]) + pd.Timedelta(minutes=1)
            ),
            "forecast_run_time must not be after issue_time",
        ),
        (lambda frame: frame.assign(lead_minutes=1), "lead_minutes must equal target_time - forecast_run_time"),
    ],
)
def test_load_nwp_weather_rejects_invalid_issued_temporal_fields(
    tmp_path: Path,
    mutation,
    error: str,
) -> None:
    issues = pd.DataFrame(
        {
            "issue_time": pd.to_datetime(["2026-01-02 08:00"]),
            "issue_date": pd.to_datetime(["2026-01-02"]),
            "csi_issue": [0.8],
            "csi_rollmean_60_at_issue": [0.8],
        }
    )
    _, _, _, nwp_weather, _ = _minimal_long_horizon_inputs(issues, horizon_minutes=60)
    nwp_path = tmp_path / "weather_nwp.csv"
    mutation(nwp_weather).to_csv(nwp_path, index=False)

    with pytest.raises(ValueError, match=error):
        _load_nwp_weather(_nwp_loader_cfg(nwp_path))


def test_load_nwp_weather_rejects_missing_issued_key(tmp_path: Path) -> None:
    issues = pd.DataFrame(
        {
            "issue_time": pd.to_datetime(["2026-01-02 08:00"]),
            "issue_date": pd.to_datetime(["2026-01-02"]),
            "csi_issue": [0.8],
            "csi_rollmean_60_at_issue": [0.8],
        }
    )
    _, _, _, nwp_weather, _ = _minimal_long_horizon_inputs(issues, horizon_minutes=60)
    nwp_path = tmp_path / "weather_nwp.csv"
    nwp_weather.drop(columns=["issue_time"]).to_csv(nwp_path, index=False)

    with pytest.raises(ValueError, match="missing=.*issue_time"):
        _load_nwp_weather(_nwp_loader_cfg(nwp_path))


def test_build_long_samples_attaches_issued_nwp_records_by_pair(tmp_path: Path) -> None:
    issues = pd.DataFrame(
        {
            "issue_time": pd.to_datetime(["2026-01-02 08:00", "2026-01-02 09:00"]),
            "issue_date": pd.to_datetime(["2026-01-02", "2026-01-02"]),
            "csi_issue": [0.8, 0.8],
            "csi_rollmean_60_at_issue": [0.8, 0.8],
        }
    )
    pv, daily_stats, weather, nwp_weather, cfg = _minimal_long_horizon_inputs(issues, horizon_minutes=60)
    nwp_weather.loc[:, "shortwave_radiation"] = [101.0, 202.0]
    nwp_path = tmp_path / "weather_nwp.csv"
    nwp_weather.to_csv(nwp_path, index=False)

    frame = _build_long_samples(
        issues,
        pv,
        daily_stats,
        weather,
        cfg,
        validation_dates=set(),
        nwp_weather=_load_nwp_weather(_nwp_loader_cfg(nwp_path)),
    )

    attached = frame.set_index("issue_time")
    assert attached.loc[pd.Timestamp("2026-01-02 08:00"), "nwp_shortwave_radiation"] == 101.0
    assert attached.loc[pd.Timestamp("2026-01-02 09:00"), "nwp_shortwave_radiation"] == 202.0
    assert (attached["nwp_forecast_run_time"] == attached.index).all()
    assert (attached["nwp_lead_minutes"] == 60.0).all()
    assert set(attached["nwp_model"]) == {"synthetic_issued_nwp"}


def _ultra_short_pv_with_missing_feature(missing_column: str) -> pd.DataFrame:
    timestamps = pd.date_range("2026-01-02 08:00", periods=2, freq="1min")
    pv = pd.DataFrame(
        {
            "timestamp": timestamps,
            "date": timestamps.normalize(),
            "pv_power_kw": [10.0, 10.0],
            "csi": [0.8, 0.8],
            "p_clear_kw": [12.0, 12.0],
            "solar_elevation": [30.0, 30.0],
        }
    )
    for column in _CSI_HISTORY_REQUIRED_COLUMNS:
        if column == "csi_issue":
            continue
        pv[column] = 0.8
    if missing_column == "csi_issue":
        pv.loc[0, "csi"] = float("nan")
    else:
        pv.loc[0, missing_column] = float("nan")
    return pv


@pytest.mark.parametrize("missing_column", ULTRA_SHORT_CSI_TRAINING_FEATURES)
def test_ultra_short_long_samples_drop_missing_csi_training_feature(missing_column: str) -> None:
    pv = _ultra_short_pv_with_missing_feature(missing_column)
    cfg = {
        "time": {"horizon_minutes": [1], "issue_frequency_minutes": 15},
        "split": {"test_dates": {}},
        "clear_sky": {"gate_threshold_kw": 0.5},
    }

    frame = _build_ultra_short_long_samples(pv, cfg, validation_dates={})

    assert frame.empty


@pytest.mark.parametrize("missing_column", ULTRA_SHORT_RAMP_TRAINING_FEATURES)
def test_ultra_short_long_samples_drop_missing_ramp_training_feature(missing_column: str) -> None:
    pv = _ultra_short_pv_with_missing_feature(missing_column)
    cfg = {
        "time": {"horizon_minutes": [1], "issue_frequency_minutes": 15},
        "split": {"test_dates": {}},
        "clear_sky": {"gate_threshold_kw": 0.5},
    }

    frame = _build_ultra_short_long_samples(pv, cfg, validation_dates={})

    assert frame.empty


@pytest.mark.parametrize("config_path", ULTRA_SHORT_TRAINING_CONFIGS)
def test_ultra_short_required_columns_cover_configured_csi_and_ramp_features(config_path: Path) -> None:
    assert set(ULTRA_SHORT_TRAINING_FEATURES_BY_CONFIG[config_path]) <= set(_CSI_HISTORY_REQUIRED_COLUMNS)


@pytest.mark.parametrize("config_path", ULTRA_SHORT_TRAINING_CONFIGS)
def test_near_term_training_configs_use_previous_day_weather_soft_features(config_path: Path) -> None:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    soft_features = {feature for feature in config["model"]["features"] if "_soft_" in feature}

    assert soft_features == PREVIOUS_DAY_WEATHER_SOFT_COLUMNS


def test_ultra_short_last_n_validation_dates_are_before_test_period() -> None:
    timestamps = pd.date_range("2026-01-01", "2026-01-05 23:59", freq="1min")
    pv = pd.DataFrame(
        {
            "date": timestamps.normalize(),
            "pv_power_kw": 1.0,
        }
    )
    cfg = {
        "split": {
            "use_validation": True,
            "validation_strategy": {"type": "last_n_days", "n_days": 1},
        }
    }

    validation_dates = _select_ultra_short_validation_dates(
        pd.DataFrame(),
        pv,
        {pd.Timestamp("2026-01-03"), pd.Timestamp("2026-01-04")},
        cfg,
    )

    assert validation_dates == {"all": ["2026-01-02"]}


def test_ultra_short_long_samples_enforce_chronological_test_cutoff() -> None:
    timestamps = pd.to_datetime(
        [
            "2026-01-02 08:00",
            "2026-01-02 08:01",
            "2026-01-03 08:00",
            "2026-01-03 08:01",
            "2026-01-04 08:00",
            "2026-01-04 08:01",
            "2026-01-06 08:00",
            "2026-01-06 08:01",
        ]
    )
    pv = pd.DataFrame(
        {
            "timestamp": timestamps,
            "date": timestamps.normalize(),
            "pv_power_kw": 10.0,
            "csi": 0.8,
            "p_clear_kw": 12.0,
            "solar_elevation": 30.0,
        }
    )
    for column in _CSI_HISTORY_REQUIRED_COLUMNS:
        if column != "csi_issue":
            pv[column] = 0.8
    cfg = {
        "time": {"horizon_minutes": [1], "issue_frequency_minutes": 15},
        "split": {"test_dates": {"all": ["2026-01-03", "2026-01-05"]}},
        "clear_sky": {"gate_threshold_kw": 0.5},
    }

    frame = _build_ultra_short_long_samples(
        pv,
        cfg,
        validation_dates={"all": ["2026-01-02", "2026-01-04"]},
    )

    split_by_issue_date = frame.set_index(frame["issue_date"].dt.strftime("%Y-%m-%d"))["split"]
    assert split_by_issue_date.to_dict() == {
        "2026-01-02": "validation",
        "2026-01-03": "test",
        "2026-01-04": "excluded_post_test",
        "2026-01-06": "excluded_post_test",
    }
    train_validation_targets = frame.loc[frame["split"].isin({"train", "validation"}), "target_time"]
    first_test_target = frame.loc[frame["split"] == "test", "target_time"].min()
    assert train_validation_targets.max() < first_test_target


def test_ultra_short_preprocessing_enforces_chronological_test_cutoff() -> None:
    pv = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-01-02", "2026-01-04"]),
            "pv_power_kw": [10.0, 10.0],
        }
    )
    labels = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-01-02", "2026-01-04"]),
            "weather_class": ["clear", "clear"],
        }
    )

    frame = _add_ultra_short_split_columns(
        pv,
        labels,
        validation_dates={},
        test_dates={pd.Timestamp("2026-01-03"), pd.Timestamp("2026-01-05")},
    )

    split_by_date = frame.set_index(frame["date"].dt.strftime("%Y-%m-%d"))["issue_split"]
    assert split_by_date["2026-01-02"] == "train_issue"
    assert split_by_date["2026-01-04"] == "excluded_post_test_issue"


def test_ultra_short_weather_soft_features_use_previous_complete_day() -> None:
    dates = pd.to_datetime(
        ["2026-01-01", "2026-01-02", "2026-01-04", "2026-01-05", "2026-01-07", "2026-01-08"]
    )
    rows = []
    for date, ratio, variability in zip(
        dates,
        [0.90, 0.50, 0.10, 0.85, 0.45, 0.15],
        [0.01, 0.20, 0.10, 0.02, 0.22, 0.12],
        strict=True,
    ):
        rows.extend(
            {
                "date": date,
                "p_clear_kw": 10.0,
                "pv_power_kw": 10.0 * ratio,
                "csi_rollstd_60": variability,
                "issue_split": "train_issue",
            }
            for _ in range(2)
        )

    frame, _ = _add_weather_soft_features(pd.DataFrame(rows), seed=42, pv_frequency="12h")
    soft_columns = sorted(column for column in frame if column.startswith("weather_") and "_soft_" in column)
    by_date = frame.groupby("date")[soft_columns].first()
    uniform = [1.0 / 3.0] * 3

    assert by_date.loc[pd.Timestamp("2026-01-01")].to_list() == pytest.approx(uniform)
    assert by_date.loc[pd.Timestamp("2026-01-02")].to_list() != pytest.approx(uniform)
    assert by_date.loc[pd.Timestamp("2026-01-04")].to_list() == pytest.approx(uniform)
    assert soft_columns == [
        "weather_prev_day_soft_0",
        "weather_prev_day_soft_1",
        "weather_prev_day_soft_2",
    ]


def test_ultra_short_weather_soft_features_exclude_low_coverage_pv_days() -> None:
    valid_dates = pd.date_range("2026-01-01", periods=6, freq="1D")
    rows = []
    for date, ratio, missing in zip(
        valid_dates,
        [0.90, 0.70, 0.50, 0.30, 0.80, 0.60],
        [False, False, True, False, False, False],
        strict=True,
    ):
        rows.extend(
            {
                "date": date,
                "p_clear_kw": 10.0,
                "pv_power_kw": float("nan") if missing else 10.0 * ratio,
                "csi_rollstd_60": 0.1 + ratio / 10.0,
                "issue_split": "train_issue",
            }
            for _ in range(1_008)
        )

    frame, meta = _add_weather_soft_features(pd.DataFrame(rows), seed=42, pv_frequency="1min")
    soft_columns = [f"weather_prev_day_soft_{idx}" for idx in range(3)]
    by_date = frame.groupby("date")[soft_columns].first()
    uniform = [1.0 / 3.0] * 3

    assert meta["fit_days"] == 5
    assert meta["coverage_excluded_days"] == ["2026-01-03"]
    assert by_date.loc[pd.Timestamp("2026-01-03")].to_list() == pytest.approx(uniform)
    assert by_date.loc[pd.Timestamp("2026-01-04")].to_list() == pytest.approx(uniform)
    assert by_date.loc[pd.Timestamp("2026-01-05")].to_list() != pytest.approx(uniform)
    np.testing.assert_allclose(by_date.sum(axis=1).to_numpy(), np.ones(len(by_date)))


def test_load_raw_weather_keeps_source_nan_without_interpolation(tmp_path: Path):
    weather_path = tmp_path / "weather.csv"
    pd.DataFrame(
        {
            "datetime": pd.date_range("2026-01-01 00:00", periods=3, freq="1h"),
            "cloud_cover": [0.0, float("nan"), 100.0],
        }
    ).to_csv(weather_path, index=False)

    weather = load_raw_weather(weather_path)
    indexed = weather.set_index("datetime")

    assert pd.isna(indexed.loc[pd.Timestamp("2026-01-01 01:00"), "cloud_cover"])
    assert pd.Timestamp("2026-01-01 00:15") not in indexed.index


def test_load_raw_weather_retains_off_grid_source_timestamps(tmp_path: Path):
    weather_path = tmp_path / "weather.csv"
    pd.DataFrame(
        {
            "datetime": ["2026-01-01 00:00", "2026-01-01 00:07", "2026-01-01 00:22", "2026-01-01 01:00"],
            "cloud_cover": [0.0, float("nan"), 40.0, 100.0],
        }
    ).to_csv(weather_path, index=False)

    weather = load_raw_weather(weather_path)
    indexed = weather.set_index("datetime")

    assert pd.isna(indexed.loc[pd.Timestamp("2026-01-01 00:07"), "cloud_cover"])
    assert indexed.loc[pd.Timestamp("2026-01-01 00:22"), "cloud_cover"] == 40.0
    assert pd.Timestamp("2026-01-01 00:15") not in indexed.index


def test_load_raw_weather_rejects_duplicate_source_timestamps(tmp_path: Path):
    weather_path = tmp_path / "weather.csv"
    pd.DataFrame(
        {
            "datetime": ["2026-01-01 00:00", "2026-01-01 00:00"],
            "cloud_cover": [0.0, 100.0],
        }
    ).to_csv(weather_path, index=False)

    with pytest.raises(ValueError, match="Duplicate weather datetime values"):
        load_raw_weather(weather_path)


def test_build_ultra_short_dataset_without_image_features(
    tmp_path: Path,
    write_synthetic_pv_csv,
    write_synthetic_weather_csv,
    write_synthetic_weather_labels_csv,
):
    pv_path = tmp_path / "pv.csv"
    weather_path = tmp_path / "weather.csv"
    labels_path = tmp_path / "weather_labels.csv"
    write_synthetic_pv_csv(pv_path)
    write_synthetic_weather_csv(weather_path)
    write_synthetic_weather_labels_csv(labels_path)

    cfg = base_site_and_time_cfg()
    cfg["split"]["use_validation"] = False
    cfg["paths"] = {
        "pv_path": str(pv_path),
        "weather_label_path": str(labels_path),
        "weather_source_path": str(weather_path),
        "dataset_path": str(tmp_path / "out" / "dataset.csv"),
        "split_path": str(tmp_path / "out" / "split.json"),
        "feature_manifest_path": str(tmp_path / "out" / "manifest.json"),
    }
    cfg["time"] = {"pv_frequency": "1min", "issue_frequency_minutes": 15, "horizon_minutes": [1, 5, 15]}
    cfg["image"] = {"enabled": False}

    outputs = build_ultra_short_dataset(cfg)

    dataset_path = Path(outputs["dataset_path"])
    assert dataset_path.exists()

    frame = pd.read_csv(dataset_path)
    assert not frame.empty
    assert REQUIRED_COLUMNS.issubset(frame.columns)
    assert {"is_interpolated_issue", "is_interpolated_target"}.issubset(frame.columns)
    assert PREVIOUS_DAY_WEATHER_SOFT_COLUMNS.issubset(frame.columns)
    assert {"weather_soft_0", "weather_soft_1", "weather_soft_2"}.isdisjoint(frame.columns)
    assert not any(col.startswith("cloud_flow_") for col in frame.columns)
    assert set(frame["horizon_min"].unique()).issubset({1, 5, 15})

    manifest_path = Path(outputs["feature_manifest_path"])
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["image_features_enabled"] is False
    assert manifest["freq"] == "15min"
    assert manifest["horizons"] == [1, 5, 15]
    assert manifest["issue_hours"] == []
    assert manifest["columns"] == list(frame.columns)
    assert set(manifest["split_counts"]) == set(frame["split"].unique())
    assert manifest["configured_test_dates"] == ["2026-01-06"]
    assert manifest["actual_test_target_dates"] == ["2026-01-06"]
    assert manifest["missing_test_target_dates"] == []
    assert manifest["unexpected_test_target_dates"] == []
    assert manifest["pv_imputation"]["status"] == "not_applied"
    assert manifest["configured_test_date_count"] == manifest["actual_test_target_date_count"] == 1
    assert pd.Timestamp(manifest["time_range"]["issue_start"]) <= pd.Timestamp(
        manifest["time_range"]["issue_end"]
    )
    assert pd.Timestamp(manifest["time_range"]["target_start"]) <= pd.Timestamp(
        manifest["time_range"]["target_end"]
    )


def test_build_ultra_short_dataset_respects_configured_time_window(
    tmp_path: Path,
    write_synthetic_pv_csv,
    write_synthetic_weather_csv,
    write_synthetic_weather_labels_csv,
):
    pv_path = tmp_path / "pv.csv"
    weather_path = tmp_path / "weather.csv"
    labels_path = tmp_path / "weather_labels.csv"
    write_synthetic_pv_csv(pv_path)
    write_synthetic_weather_csv(weather_path)
    write_synthetic_weather_labels_csv(labels_path)

    cfg = base_site_and_time_cfg()
    cfg["split"]["use_validation"] = False
    cfg["split"]["test_dates"] = {}
    cfg["paths"] = {
        "pv_path": str(pv_path),
        "weather_label_path": str(labels_path),
        "weather_source_path": str(weather_path),
        "dataset_path": str(tmp_path / "out" / "dataset.csv"),
        "split_path": str(tmp_path / "out" / "split.json"),
        "feature_manifest_path": str(tmp_path / "out" / "manifest.json"),
    }
    cfg["time"] = {
        "start": "2026-01-02",
        "end": "2026-01-04",
        "pv_frequency": "1min",
        "issue_frequency_minutes": 15,
        "horizon_minutes": [1, 5, 15],
    }
    cfg["image"] = {"enabled": False}

    outputs = build_ultra_short_dataset(cfg)

    frame = pd.read_csv(outputs["dataset_path"], parse_dates=["issue_time", "target_time"])
    assert not frame.empty
    assert frame["issue_time"].ge(pd.Timestamp("2026-01-02")).all()
    assert frame["target_time"].le(pd.Timestamp("2026-01-04 23:59:59")).all()


def test_build_day_ahead_dataset_produces_required_schema(
    tmp_path: Path,
    write_synthetic_pv_csv,
    write_synthetic_weather_csv,
):
    pv_path = tmp_path / "pv.csv"
    weather_path = tmp_path / "weather.csv"
    write_synthetic_pv_csv(pv_path)
    write_synthetic_weather_csv(weather_path)

    cfg = base_site_and_time_cfg()
    cfg["paths"] = {
        "pv_path": str(pv_path),
        "weather_source_path": str(weather_path),
        "weather_nwp_path": str(weather_path),
        "weather_extended_path": str(weather_path),
        "dataset_path": str(tmp_path / "out" / "dataset.csv"),
        "feature_manifest_path": str(tmp_path / "out" / "manifest.json"),
    }
    cfg["time"] = {"issue_hours_local": [8, 20], "horizon_minutes": [15, 30, 60]}
    _configure_synthetic_issued_nwp(cfg, tmp_path=tmp_path, weather_path=weather_path)

    outputs = build_day_ahead_dataset(cfg)

    dataset_path = Path(outputs["dataset_path"])
    assert dataset_path.exists()
    frame = pd.read_csv(dataset_path, parse_dates=["issue_date", "issue_time", "target_time"])
    assert not frame.empty
    assert REQUIRED_COLUMNS.issubset(frame.columns)
    assert {"is_interpolated_issue", "is_interpolated_target"}.issubset(frame.columns)
    for feature in DAY_AHEAD_FEATURES + OPTIONAL_FEATURES:
        assert feature in frame.columns, f"missing feature column: {feature}"
    assert set(frame["split"].unique()).issubset({"train", "test"})
    assert frame["horizon_min"].isin([15, 30, 60]).all()
    assert frame["issue_date"].dt.normalize().nunique() <= N_DAYS


def test_build_day_ahead_dataset_creates_validation_split_and_manifest(
    tmp_path: Path,
    write_synthetic_pv_csv,
    write_synthetic_weather_csv,
):
    pv_path = tmp_path / "pv.csv"
    weather_path = tmp_path / "weather.csv"
    write_synthetic_pv_csv(pv_path)
    write_synthetic_weather_csv(weather_path)

    cfg = base_site_and_time_cfg()
    cfg["paths"] = {
        "pv_path": str(pv_path),
        "weather_source_path": str(weather_path),
        "weather_nwp_path": str(weather_path),
        "weather_extended_path": str(weather_path),
        "dataset_path": str(tmp_path / "out" / "dataset.csv"),
        "feature_manifest_path": str(tmp_path / "out" / "manifest.json"),
    }
    cfg["time"] = {
        "start": "2026-01-01",
        "end": "2026-01-06",
        "issue_hours_local": [8, 20],
        "horizon_minutes": [15, 30, 60],
    }
    cfg["split"]["validation_strategy"] = {"type": "last_n_days", "n_days": 1}
    _configure_synthetic_issued_nwp(cfg, tmp_path=tmp_path, weather_path=weather_path)

    outputs = build_day_ahead_dataset(cfg)

    frame = pd.read_csv(outputs["dataset_path"], parse_dates=["issue_time", "target_time"])
    assert {"train", "validation", "test"}.issubset(set(frame["split"]))
    assert frame.loc[frame["split"] == "validation", "target_time"].dt.normalize().eq(
        pd.Timestamp("2026-01-05")
    ).all()

    manifest = json.loads(Path(outputs["manifest_path"]).read_text(encoding="utf-8"))
    assert manifest["columns"] == list(frame.columns)
    assert manifest["freq"] == "15min"
    assert manifest["horizons"] == [15, 30, 60]
    assert manifest["issue_hours"] == [8, 20]
    assert manifest["split_counts"] == {key: int(value) for key, value in frame["split"].value_counts().to_dict().items()}
    assert manifest["validation_rows"] == int((frame["split"] == "validation").sum())
    assert manifest["nwp_input_contract"]["status"] == "satisfied"
    assert manifest["nwp_input_contract"]["record_shape"] == "issued_forecast_records"
    assert manifest["nwp_input_contract"]["record_count"] > 0
    actual_validation_dates = sorted(
        frame.loc[frame["split"] == "validation", "target_time"].dt.normalize().dt.strftime("%Y-%m-%d").unique()
    )
    assert manifest["validation_dates"] == actual_validation_dates
    assert manifest["configured_test_dates"] == ["2026-01-06"]
    assert manifest["actual_test_target_dates"] == ["2026-01-06"]
    assert manifest["pv_imputation"]["status"] == "not_applied"
    assert manifest["missing_test_target_dates"] == []
    assert manifest["unexpected_test_target_dates"] == []
    assert manifest["configured_test_date_count"] == manifest["actual_test_target_date_count"] == 1
    assert pd.Timestamp(manifest["time_range"]["issue_start"]) == frame["issue_time"].min()
    assert pd.Timestamp(manifest["time_range"]["target_end"]) == frame["target_time"].max()


def test_build_day_ahead_dataset_preserves_observed_and_nwp_weather_nans(
    tmp_path: Path,
    write_synthetic_pv_csv,
    write_synthetic_weather_csv,
):
    pv_path = tmp_path / "pv.csv"
    weather_path = tmp_path / "weather.csv"
    nwp_path = tmp_path / "weather_nwp.csv"
    write_synthetic_pv_csv(pv_path)
    write_synthetic_weather_csv(weather_path)

    observed = pd.read_csv(weather_path)
    nwp = observed.copy()
    observed.loc[observed["datetime"] == "2026-01-02 08:00:00", "cloud_cover"] = float("nan")
    nwp.loc[nwp["datetime"] == "2026-01-02 09:00:00", "shortwave_radiation"] = float("nan")
    observed.to_csv(weather_path, index=False)
    nwp_source_path = tmp_path / "weather_nwp_source.csv"
    nwp.to_csv(nwp_source_path, index=False)

    cfg = base_site_and_time_cfg()
    cfg["paths"] = {
        "pv_path": str(pv_path),
        "weather_source_path": str(weather_path),
        "weather_extended_path": str(weather_path),
        "weather_nwp_path": str(nwp_path),
        "dataset_path": str(tmp_path / "out" / "dataset.csv"),
        "feature_manifest_path": str(tmp_path / "out" / "manifest.json"),
    }
    cfg["time"] = {
        "start": "2026-01-01",
        "end": "2026-01-06",
        "issue_hours_local": [8],
        "horizon_minutes": [60],
    }
    _write_synthetic_issued_nwp_csv(nwp_path, weather_path=nwp_source_path, cfg=cfg)

    outputs = build_day_ahead_dataset(cfg)

    frame = pd.read_csv(outputs["dataset_path"], parse_dates=["issue_time", "target_time"])
    sample = frame.loc[
        (frame["issue_time"] == pd.Timestamp("2026-01-02 08:00"))
        & (frame["target_time"] == pd.Timestamp("2026-01-02 09:00"))
    ]
    assert len(sample) == 1
    assert pd.isna(sample["obs_cloud_cover_issue_hour"].iloc[0])
    assert pd.isna(sample["nwp_shortwave_radiation"].iloc[0])


def test_day_ahead_manifest_records_actual_validation_dates(
    tmp_path: Path,
    write_synthetic_pv_csv,
    write_synthetic_weather_csv,
):
    pv_path = tmp_path / "pv.csv"
    weather_path = tmp_path / "weather.csv"
    write_synthetic_pv_csv(pv_path)
    write_synthetic_weather_csv(weather_path)

    cfg = base_site_and_time_cfg()
    cfg["split"]["test_dates"] = {"all": ["2026-01-02", "2026-01-03", "2026-01-04", "2026-01-05", "2026-01-06"]}
    cfg["split"]["validation_strategy"] = {"type": "last_n_days", "n_days": 1}
    cfg["paths"] = {
        "pv_path": str(pv_path),
        "weather_source_path": str(weather_path),
        "weather_nwp_path": str(weather_path),
        "weather_extended_path": str(weather_path),
        "dataset_path": str(tmp_path / "out" / "dataset.csv"),
        "feature_manifest_path": str(tmp_path / "out" / "manifest.json"),
    }
    cfg["time"] = {
        "start": "2026-01-01",
        "end": "2026-01-06",
        "issue_hours_local": [20],
        "horizon_minutes": [240],
    }
    _configure_synthetic_issued_nwp(cfg, tmp_path=tmp_path, weather_path=weather_path)

    outputs = build_day_ahead_dataset(cfg)

    frame = pd.read_csv(outputs["dataset_path"], parse_dates=["target_time"])
    manifest = json.loads(Path(outputs["manifest_path"]).read_text(encoding="utf-8"))
    actual_validation_dates = sorted(
        frame.loc[frame["split"] == "validation", "target_time"].dt.normalize().dt.strftime("%Y-%m-%d").unique()
    )

    assert actual_validation_dates == []
    assert manifest["validation_dates"] == actual_validation_dates


def test_build_day_ahead_dataset_respects_configured_time_window(
    tmp_path: Path,
    write_synthetic_pv_csv,
    write_synthetic_weather_csv,
):
    pv_path = tmp_path / "pv.csv"
    weather_path = tmp_path / "weather.csv"
    write_synthetic_pv_csv(pv_path)
    write_synthetic_weather_csv(weather_path)

    cfg = base_site_and_time_cfg()
    cfg["split"]["test_dates"] = {}
    cfg["paths"] = {
        "pv_path": str(pv_path),
        "weather_source_path": str(weather_path),
        "weather_nwp_path": str(weather_path),
        "weather_extended_path": str(weather_path),
        "dataset_path": str(tmp_path / "out" / "dataset.csv"),
        "feature_manifest_path": str(tmp_path / "out" / "manifest.json"),
    }
    cfg["time"] = {
        "start": "2026-01-02",
        "end": "2026-01-04",
        "issue_hours_local": [8, 20],
        "horizon_minutes": [15, 30, 60],
    }
    _configure_synthetic_issued_nwp(cfg, tmp_path=tmp_path, weather_path=weather_path)

    outputs = build_day_ahead_dataset(cfg)

    frame = pd.read_csv(outputs["dataset_path"], parse_dates=["issue_time", "target_time"])
    assert not frame.empty
    assert frame["issue_time"].ge(pd.Timestamp("2026-01-02")).all()
    assert frame["target_time"].le(pd.Timestamp("2026-01-04 23:59:59")).all()


def test_build_day_ahead_dataset_requires_nwp_input(
    tmp_path: Path,
    write_synthetic_pv_csv,
    write_synthetic_weather_csv,
):
    pv_path = tmp_path / "pv.csv"
    weather_path = tmp_path / "weather.csv"
    write_synthetic_pv_csv(pv_path)
    write_synthetic_weather_csv(weather_path)

    cfg = base_site_and_time_cfg()
    cfg["paths"] = {
        "pv_path": str(pv_path),
        "weather_source_path": str(weather_path),
        "weather_extended_path": str(weather_path),
        "dataset_path": str(tmp_path / "out" / "dataset.csv"),
        "feature_manifest_path": str(tmp_path / "out" / "manifest.json"),
    }
    cfg["time"] = {"issue_hours_local": [8], "horizon_minutes": [15]}

    with pytest.raises(FileNotFoundError, match="NWP weather"):
        build_day_ahead_dataset(cfg)


def test_build_day_ahead_dataset_rejects_missing_configured_test_target_date(
    tmp_path: Path,
    write_synthetic_pv_csv,
    write_synthetic_weather_csv,
):
    pv_path = tmp_path / "pv.csv"
    weather_path = tmp_path / "weather.csv"
    dataset_path = tmp_path / "out" / "dataset.csv"
    manifest_path = tmp_path / "out" / "manifest.json"
    write_synthetic_pv_csv(pv_path)
    write_synthetic_weather_csv(weather_path)

    cfg = base_site_and_time_cfg()
    cfg["split"]["test_dates"] = {"all": ["2026-01-07"]}
    cfg["paths"] = {
        "pv_path": str(pv_path),
        "weather_source_path": str(weather_path),
        "weather_nwp_path": str(weather_path),
        "weather_extended_path": str(weather_path),
        "dataset_path": str(dataset_path),
        "feature_manifest_path": str(manifest_path),
    }
    cfg["time"] = {
        "start": "2026-01-01",
        "end": "2026-01-06",
        "issue_hours_local": [8],
        "horizon_minutes": [15],
    }
    _configure_synthetic_issued_nwp(cfg, tmp_path=tmp_path, weather_path=weather_path)

    with pytest.raises(ValueError, match="Test target-date contract failed: missing=\\['2026-01-07'\\]"):
        build_day_ahead_dataset(cfg)

    assert not dataset_path.exists()
    assert not manifest_path.exists()


def test_build_day_ahead_dataset_requires_all_nwp_columns(
    tmp_path: Path,
    write_synthetic_pv_csv,
    write_synthetic_weather_csv,
):
    pv_path = tmp_path / "pv.csv"
    weather_path = tmp_path / "weather.csv"
    nwp_path = tmp_path / "weather_nwp.csv"
    write_synthetic_pv_csv(pv_path)
    write_synthetic_weather_csv(weather_path)

    cfg = base_site_and_time_cfg()
    cfg["paths"] = {
        "pv_path": str(pv_path),
        "weather_source_path": str(weather_path),
        "weather_nwp_path": str(nwp_path),
        "weather_extended_path": str(weather_path),
        "dataset_path": str(tmp_path / "out" / "dataset.csv"),
        "feature_manifest_path": str(tmp_path / "out" / "manifest.json"),
    }
    cfg["time"] = {"issue_hours_local": [8], "horizon_minutes": [15]}
    _write_synthetic_issued_nwp_csv(nwp_path, weather_path=weather_path, cfg=cfg)
    pd.read_csv(nwp_path).drop(columns=["direct_radiation"]).to_csv(nwp_path, index=False)

    with pytest.raises(ValueError, match="missing=.*direct_radiation"):
        build_day_ahead_dataset(cfg)


def test_build_day_ahead_dataset_excludes_held_out_issue_dates_from_train(
    tmp_path: Path,
    write_synthetic_pv_csv,
    write_synthetic_weather_csv,
):
    pv_path = tmp_path / "pv.csv"
    weather_path = tmp_path / "weather.csv"
    write_synthetic_pv_csv(pv_path)
    write_synthetic_weather_csv(weather_path)

    cfg = base_site_and_time_cfg()
    cfg["split"]["test_dates"] = {"all": ["2026-01-04"]}
    cfg["split"]["validation_strategy"] = {"type": "last_n_days", "n_days": 1}
    cfg["paths"] = {
        "pv_path": str(pv_path),
        "weather_source_path": str(weather_path),
        "weather_nwp_path": str(weather_path),
        "weather_extended_path": str(weather_path),
        "dataset_path": str(tmp_path / "out" / "dataset.csv"),
        "feature_manifest_path": str(tmp_path / "out" / "manifest.json"),
    }
    cfg["time"] = {
        "start": "2026-01-01",
        "end": "2026-01-06",
        "issue_hours_local": [20],
        "horizon_minutes": [240],
    }
    _configure_synthetic_issued_nwp(cfg, tmp_path=tmp_path, weather_path=weather_path)

    outputs = build_day_ahead_dataset(cfg)

    frame = pd.read_csv(outputs["dataset_path"], parse_dates=["issue_time", "target_time"])
    train_issue_dates = frame.loc[frame["split"] == "train", "issue_time"].dt.normalize()
    assert not train_issue_dates.isin({pd.Timestamp("2026-01-04"), pd.Timestamp("2026-01-06")}).any()
    assert "excluded_post_test" in set(frame["split"])


def test_build_day_ahead_dataset_excludes_post_test_dates_from_gmm_fit(
    tmp_path: Path,
    write_synthetic_pv_csv,
    write_synthetic_weather_csv,
) -> None:
    pv_path = tmp_path / "pv.csv"
    weather_path = tmp_path / "weather.csv"
    write_synthetic_pv_csv(pv_path)
    write_synthetic_weather_csv(weather_path)

    cfg = base_site_and_time_cfg()
    cfg["split"]["test_dates"] = {"all": ["2026-01-04"]}
    cfg["split"]["validation_strategy"] = {"type": "last_n_days", "n_days": 1}
    cfg["paths"] = {
        "pv_path": str(pv_path),
        "weather_source_path": str(weather_path),
        "weather_nwp_path": str(weather_path),
        "weather_extended_path": str(weather_path),
        "dataset_path": str(tmp_path / "out" / "dataset.csv"),
        "feature_manifest_path": str(tmp_path / "out" / "manifest.json"),
    }
    cfg["time"] = {
        "start": "2026-01-01",
        "end": "2026-01-06",
        "issue_hours_local": [8],
        "horizon_minutes": [15],
    }
    _configure_synthetic_issued_nwp(cfg, tmp_path=tmp_path, weather_path=weather_path)

    outputs = build_day_ahead_dataset(cfg)

    manifest = json.loads(Path(outputs["manifest_path"]).read_text(encoding="utf-8"))
    assert manifest["gmm"]["fit_days"] == 2


def test_build_long_samples_excludes_held_out_issue_dates():
    issues = pd.DataFrame(
        {
            "issue_time": pd.to_datetime(["2026-01-02 08:00", "2026-01-04 08:00"]),
            "issue_date": pd.to_datetime(["2026-01-02", "2026-01-04"]),
            "csi_issue": [0.8, 0.8],
            "csi_rollmean_60_at_issue": [0.8, 0.8],
        }
    )
    pv, daily_stats, weather, nwp_weather, cfg = _minimal_long_horizon_inputs(issues, horizon_minutes=1020)

    frame = _build_long_samples(
        issues,
        pv,
        daily_stats,
        weather,
        cfg,
        validation_dates={pd.Timestamp("2026-01-02")},
        nwp_weather=nwp_weather,
    )

    split_by_issue_date = frame.set_index(frame["issue_date"].dt.strftime("%Y-%m-%d"))["split"].to_dict()
    assert split_by_issue_date["2026-01-02"] == "excluded_validation_issue"
    assert split_by_issue_date["2026-01-04"] == "excluded_post_test"


def test_build_long_samples_prioritizes_target_split_over_held_out_issue():
    issues = pd.DataFrame(
        {
            "issue_time": pd.to_datetime(["2026-01-02 08:00", "2026-01-03 08:00"]),
            "issue_date": pd.to_datetime(["2026-01-02", "2026-01-03"]),
            "csi_issue": [0.8, 0.8],
            "csi_rollmean_60_at_issue": [0.8, 0.8],
        }
    )
    pv, daily_stats, weather, nwp_weather, cfg = _minimal_long_horizon_inputs(issues, horizon_minutes=1020)
    cfg["split"]["test_dates"] = {"all": ["2026-01-03"]}

    frame = _build_long_samples(
        issues,
        pv,
        daily_stats,
        weather,
        cfg,
        validation_dates={pd.Timestamp("2026-01-02"), pd.Timestamp("2026-01-04")},
        nwp_weather=nwp_weather,
    )

    split_by_issue_date = frame.set_index(frame["issue_date"].dt.strftime("%Y-%m-%d"))["split"].to_dict()
    assert split_by_issue_date["2026-01-02"] == "test"
    assert split_by_issue_date["2026-01-03"] == "excluded_post_test"


def test_day_ahead_long_samples_enforce_chronological_test_cutoff() -> None:
    issues = pd.DataFrame(
        {
            "issue_time": pd.to_datetime(
                ["2026-01-02 08:00", "2026-01-03 08:00", "2026-01-04 08:00", "2026-01-06 08:00"]
            ),
            "issue_date": pd.to_datetime(["2026-01-02", "2026-01-03", "2026-01-04", "2026-01-06"]),
            "csi_issue": [0.8, 0.8, 0.8, 0.8],
            "csi_rollmean_60_at_issue": [0.8, 0.8, 0.8, 0.8],
        }
    )
    pv, daily_stats, weather, nwp_weather, cfg = _minimal_long_horizon_inputs(issues, horizon_minutes=30)
    cfg["split"]["test_dates"] = {"all": ["2026-01-03", "2026-01-05"]}

    frame = _build_long_samples(
        issues,
        pv,
        daily_stats,
        weather,
        cfg,
        validation_dates={pd.Timestamp("2026-01-02"), pd.Timestamp("2026-01-04")},
        nwp_weather=nwp_weather,
    )

    split_by_issue_date = frame.set_index(frame["issue_date"].dt.strftime("%Y-%m-%d"))["split"]
    assert split_by_issue_date.to_dict() == {
        "2026-01-02": "validation",
        "2026-01-03": "test",
        "2026-01-04": "excluded_post_test",
        "2026-01-06": "excluded_post_test",
    }
    train_validation_targets = frame.loc[frame["split"].isin({"train", "validation"}), "target_time"]
    first_test_target = frame.loc[frame["split"] == "test", "target_time"].min()
    assert train_validation_targets.max() < first_test_target


def test_build_long_samples_drops_rows_with_missing_required_pv_state():
    issues = pd.DataFrame(
        {
            "issue_time": pd.date_range("2026-01-02 08:00", periods=6, freq="1h"),
            "issue_date": [pd.Timestamp("2026-01-02")] * 6,
            "csi_issue": [0.8, float("nan"), 0.8, 0.8, 0.8, 0.8],
            "csi_rollmean_60_at_issue": [0.8, 0.8, float("nan"), 0.8, 0.8, 0.8],
        }
    )
    pv, daily_stats, weather, nwp_weather, cfg = _minimal_long_horizon_inputs(issues, horizon_minutes=30)
    pv.loc[3, "pv_power_kw"] = float("nan")
    pv.loc[4, "csi"] = float("nan")
    pv.loc[5, "p_clear_kw"] = float("nan")

    frame = _build_long_samples(
        issues,
        pv,
        daily_stats,
        weather,
        cfg,
        validation_dates=set(),
        nwp_weather=nwp_weather,
    )

    assert len(frame) == 1
    assert frame["issue_time"].iloc[0] == pd.Timestamp("2026-01-02 08:00")


def test_build_long_samples_fills_missing_weather_soft_labels_uniformly():
    issues = pd.DataFrame(
        {
            "issue_time": pd.to_datetime(["2026-01-02 08:00"]),
            "issue_date": pd.to_datetime(["2026-01-02"]),
            "csi_issue": [0.8],
            "csi_rollmean_60_at_issue": [0.8],
        }
    )
    pv, daily_stats, weather, nwp_weather, cfg = _minimal_long_horizon_inputs(issues, horizon_minutes=30)
    for column in ["weather_soft_0", "weather_soft_1", "weather_soft_2"]:
        daily_stats[column] = float("nan")

    frame = _build_long_samples(
        issues,
        pv,
        daily_stats,
        weather,
        cfg,
        validation_dates=set(),
        nwp_weather=nwp_weather,
    )

    assert len(frame) == 1
    for column in ["weather_soft_0", "weather_soft_1", "weather_soft_2"]:
        assert frame[column].iloc[0] == pytest.approx(1.0 / 3.0)


def test_select_validation_dates_rejects_insufficient_valid_days():
    cfg = {"split": {"validation_strategy": {"type": "last_n_days", "n_days": 3}}}
    valid_dates = {pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-02")}

    with pytest.raises(ValueError, match="Not enough valid training days"):
        _select_validation_dates(valid_dates, set(), cfg)


def test_day_ahead_last_n_validation_dates_are_before_test_period() -> None:
    valid_dates = {
        pd.Timestamp("2026-01-01"),
        pd.Timestamp("2026-01-02"),
        pd.Timestamp("2026-01-03"),
        pd.Timestamp("2026-01-04"),
        pd.Timestamp("2026-01-05"),
    }
    test_dates = {pd.Timestamp("2026-01-03"), pd.Timestamp("2026-01-04")}
    cfg = {"split": {"validation_strategy": {"type": "last_n_days", "n_days": 1}}}

    validation_dates = _select_validation_dates(valid_dates, test_dates, cfg)

    assert validation_dates == {pd.Timestamp("2026-01-02")}


class _FakeResponse:
    def __init__(self, payload: dict):
        self._payload = payload
        self.status_code = 200

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return self._payload


def test_fetch_open_meteo_archive_writes_csv(tmp_path: Path, monkeypatch):
    hourly_vars = ["shortwave_radiation", "temperature_2m"]
    times = pd.date_range("2026-01-01", periods=48, freq="1h")
    payload = {
        "hourly": {
            "time": [timestamp.isoformat() for timestamp in times],
            "shortwave_radiation": [100.0] * len(times),
            "temperature_2m": [15.0] * len(times),
        }
    }
    captured = {}

    def fake_get(url, params, timeout):
        captured["url"] = url
        captured["params"] = params
        return _FakeResponse(payload)

    monkeypatch.setattr("solar_power_forecast.data.weather_download.requests.get", fake_get)

    output_path = tmp_path / "weather.csv"
    summary = fetch_open_meteo_archive(
        latitude=30.0,
        longitude=120.0,
        start_date="2026-01-01",
        end_date="2026-01-02",
        output_path=output_path,
        hourly_vars=hourly_vars,
    )

    assert output_path.exists()
    assert summary["rows"] == len(times)
    assert captured["params"]["hourly"] == ",".join(hourly_vars)

    frame = pd.read_csv(output_path)
    assert list(frame.columns) == ["datetime", "shortwave_radiation", "temperature_2m"]
    assert len(frame) == len(times)


def test_fetch_open_meteo_nwp_writes_forecast_provenance(tmp_path: Path, monkeypatch):
    hourly_vars = ["shortwave_radiation", "temperature_2m"]
    times = pd.date_range("2026-01-01", periods=24, freq="1h")
    payload = {
        "hourly": {
            "time": [timestamp.isoformat() for timestamp in times],
            "shortwave_radiation": [100.0] * len(times),
            "temperature_2m": [15.0] * len(times),
        }
    }
    captured = {}

    def fake_get(url, params, timeout):
        captured["url"] = url
        captured["params"] = params
        return _FakeResponse(payload)

    monkeypatch.setattr("solar_power_forecast.data.weather_download.requests.get", fake_get)

    output_path = tmp_path / "weather_nwp.csv"
    summary = fetch_open_meteo_nwp(
        latitude=30.0,
        longitude=120.0,
        start_date="2026-01-01",
        end_date="2026-01-01",
        output_path=output_path,
        hourly_vars=hourly_vars,
        spatial_mode="single",
    )

    metadata = json.loads(output_path.with_suffix(".meta.json").read_text(encoding="utf-8"))

    assert summary["nwp_model"] == "ecmwf_ifs"
    assert captured["url"] == OPEN_METEO_FORECAST_URL
    assert captured["params"]["models"] == "ecmwf_ifs"
    assert metadata["source"] == "historical_forecast"
    assert metadata["api_url"] == OPEN_METEO_FORECAST_URL
    assert metadata["model"] == "ecmwf_ifs"
    assert metadata["hourly_variables"] == hourly_vars
    assert metadata["rows"] == len(times)
    assert metadata["missing"] == {column: 0 for column in hourly_vars}


def test_all_dataset_build_configs_load(monkeypatch):
    config_paths = sorted((ROOT / "configs" / "dataset_build").glob("*.yaml"))
    monkeypatch.setenv("RAW_DATA_ROOT", "/tmp/solar-forecast-raw")

    assert len(config_paths) == 10
    for config_path in config_paths:
        config = DatasetBuildConfig.from_yaml(config_path)
        assert config.site_name


@pytest.mark.parametrize("scale", ["day_ahead", "short_term", "medium_term"])
def test_stanford_long_horizon_configs_share_canonical_21_day_test_window(scale: str) -> None:
    config = DatasetBuildConfig.from_yaml(ROOT / f"configs/dataset_build/stanford_{scale}.yaml").raw
    configured_dates = sorted(
        date
        for dates in config["split"]["test_dates"].values()
        for date in dates
    )

    assert configured_dates == [
        f"2019-10-{day:02d}"
        for day in range(5, 26)
    ]
