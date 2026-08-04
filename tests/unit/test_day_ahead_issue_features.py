from __future__ import annotations

import numpy as np
import pandas as pd

from solar_power_forecast.data.long_horizon_dataset import (
    _add_csi_history_minimal,
    _attach_issue_features,
)
from solar_power_forecast.data.solar_physics import add_csi


def _issue_features_frame(*, night: bool, missing_power: bool) -> pd.DataFrame:
    timestamps = pd.date_range("2026-04-20 19:01", periods=60, freq="1min")
    power = np.zeros(len(timestamps)) if night else np.full(len(timestamps), 5.0)
    clear_power = np.zeros(len(timestamps)) if night else np.full(len(timestamps), 10.0)
    if missing_power:
        power[38 if night else -1] = np.nan

    pv = pd.DataFrame(
        {
            "timestamp": timestamps,
            "pv_power_kw": power,
            "p_clear_kw": clear_power,
        }
    )
    pv = add_csi(pv, power_col="pv_power_kw", p_clear_col="p_clear_kw")
    pv = _add_csi_history_minimal(pv)
    return pv


def test_night_issue_uses_zero_csi_state_when_night_power_is_missing() -> None:
    pv = _issue_features_frame(night=True, missing_power=True)
    issues = pd.DataFrame(
        {
            "issue_time": [pd.Timestamp("2026-04-20 20:00")],
            "issue_date": [pd.Timestamp("2026-04-20")],
        }
    )

    attached = _attach_issue_features(issues, pv)

    assert attached.loc[0, "csi_issue"] == 0.0
    assert attached.loc[0, "csi_rollmean_60_at_issue"] == 0.0
    assert attached.loc[0, "csi_rollstd_60"] == 0.0
    assert pd.isna(pv.loc[pv["timestamp"] == pd.Timestamp("2026-04-20 19:39"), "pv_power_kw"]).all()


def test_daytime_issue_preserves_missing_pv_csi_state() -> None:
    pv = _issue_features_frame(night=False, missing_power=True)
    issues = pd.DataFrame(
        {
            "issue_time": [pd.Timestamp("2026-04-20 20:00")],
            "issue_date": [pd.Timestamp("2026-04-20")],
        }
    )

    attached = _attach_issue_features(issues, pv)

    assert pd.isna(attached.loc[0, "csi_issue"])
    assert pd.isna(attached.loc[0, "csi_rollmean_60_at_issue"])
