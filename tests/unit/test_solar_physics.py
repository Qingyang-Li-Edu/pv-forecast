"""Unit tests for clear-sky index semantics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from solar_power_forecast.data.solar_physics import add_csi, flag_csi_outliers


def test_night_missing_pv_gets_zero_model_csi_and_nan_raw_csi() -> None:
    pv = pd.DataFrame(
        {
            "pv_power_kw": [np.nan],
            "p_clear_kw": [0.0],
            "solar_elevation": [-12.0],
        }
    )

    actual = add_csi(
        pv,
        power_col="pv_power_kw",
        p_clear_col="p_clear_kw",
        raw_csi_col="csi_raw",
    )

    assert actual.loc[0, "csi"] == 0.0
    assert pd.isna(actual.loc[0, "csi_raw"])


def test_night_nonzero_pv_does_not_create_a_csi_outlier() -> None:
    pv = pd.DataFrame(
        {
            "pv_power_kw": [4.0],
            "p_clear_kw": [0.0],
            "solar_elevation": [-8.0],
        }
    )

    actual = add_csi(
        pv,
        power_col="pv_power_kw",
        p_clear_col="p_clear_kw",
        raw_csi_col="csi_raw",
    )
    actual = flag_csi_outliers(actual, csi_col="csi_raw")

    assert actual.loc[0, "csi"] == 0.0
    assert pd.isna(actual.loc[0, "csi_raw"])
    assert not actual.loc[0, "is_csi_outlier"]


def test_daytime_raw_csi_flags_anomaly_before_model_clipping() -> None:
    pv = pd.DataFrame(
        {
            "pv_power_kw": [20.0],
            "p_clear_kw": [10.0],
            "solar_elevation": [36.0],
        }
    )

    actual = add_csi(
        pv,
        power_col="pv_power_kw",
        p_clear_col="p_clear_kw",
        clip_max=1.5,
        raw_csi_col="csi_raw",
    )
    actual = flag_csi_outliers(actual, csi_col="csi_raw", csi_upper=1.5)

    assert actual.loc[0, "csi_raw"] == 2.0
    assert actual.loc[0, "csi"] == 1.5
    assert actual.loc[0, "is_csi_outlier"]


def test_daytime_missing_pv_preserves_missing_csi() -> None:
    pv = pd.DataFrame(
        {
            "pv_power_kw": [np.nan],
            "p_clear_kw": [10.0],
            "solar_elevation": [36.0],
        }
    )

    actual = add_csi(
        pv,
        power_col="pv_power_kw",
        p_clear_col="p_clear_kw",
        raw_csi_col="csi_raw",
    )

    assert pd.isna(actual.loc[0, "csi_raw"])
    assert pd.isna(actual.loc[0, "csi"])
