"""Dataframe contracts used by the PV pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

REQUIRED_COLUMNS = frozenset({
    "split",
    "issue_time",
    "target_time",
    "horizon_min",
    "target",
    "csi_target",
    "csi_issue",
    "p_clear_target",
    "is_generation_time",
})


@dataclass
class PVForecastDataset:
    frame: pd.DataFrame
    timestamp_col: str = "target_time"
    target_col: str = "target"
    issue_time_col: str = "issue_time"
    horizon_col: str = "horizon_min"
    split_col: str = "split"

    def __post_init__(self) -> None:
        missing = sorted(REQUIRED_COLUMNS - set(self.frame.columns))
        if missing:
            raise KeyError(f"Missing required columns: {missing}")

    def with_frame(self, frame: pd.DataFrame) -> PVForecastDataset:
        return PVForecastDataset(
            frame=frame,
            timestamp_col=self.timestamp_col,
            target_col=self.target_col,
            issue_time_col=self.issue_time_col,
            horizon_col=self.horizon_col,
            split_col=self.split_col,
        )

    def split_by_column(
        self,
        train_vals: list[str],
        val_vals: list[str],
        test_vals: list[str],
    ) -> tuple[PVForecastDataset, PVForecastDataset, PVForecastDataset]:
        col = self.split_col
        train = self.with_frame(self.frame.loc[self.frame[col].isin(train_vals)].copy())
        val = self.with_frame(self.frame.loc[self.frame[col].isin(val_vals)].copy())
        test = self.with_frame(self.frame.loc[self.frame[col].isin(test_vals)].copy())
        return train, val, test

    def filter_horizons(self, horizons: set[int]) -> PVForecastDataset:
        if not horizons:
            return self
        mask = self.frame[self.horizon_col].astype(int).isin(horizons)
        return self.with_frame(self.frame.loc[mask].copy().reset_index(drop=True))

    def filter_issue_hours(self, hours: list[int]) -> PVForecastDataset:
        if not hours:
            return self
        issue_time = pd.to_datetime(self.frame[self.issue_time_col])
        mask = issue_time.dt.hour.isin(hours)
        return self.with_frame(self.frame.loc[mask].copy().reset_index(drop=True))

    def __len__(self) -> int:
        return len(self.frame)
