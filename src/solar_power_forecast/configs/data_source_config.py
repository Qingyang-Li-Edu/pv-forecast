"""Data source configuration."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DataSourceConfig:
    path: str = ""
    site: str = ""
    plant_id: str = ""
    freq: str = "15min"
    timezone: str = "Asia/Shanghai"
    capacity_kw: float = 0.0
    csi_clip_max: float = 1.25
    pred_csi_clip_max: float = 1.25
    gate_threshold_kw: float = 0.5
    issue_hours_local: tuple[int, ...] = ()

