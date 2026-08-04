"""Configuration for the raw-data -> Feature CSV dataset builders."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

_SUPPORTED_SCALES = frozenset({"single_point", "ultra_short", "day_ahead", "medium_term", "short_term"})
_REQUIRED_SECTIONS = ("project", "paths", "site", "time", "split", "clear_sky")


@dataclass(frozen=True)
class DatasetBuildConfig:
    """Top-level dataset-build configuration.

    The nested section shapes (``paths``, ``split``, ``image``, ...) vary
    enough between scales and sites that typing every field adds ceremony
    without payoff — the builders already consume this as a plain dict, so
    ``raw`` is passed straight through unchanged (same pattern as
    ``PipelineConfig.raw``).
    """

    site_name: str = ""
    scale_name: str = "day_ahead"
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str | Path, *, scale_name: str | None = None) -> "DatasetBuildConfig":
        config_path = Path(path)
        text = config_path.read_text(encoding="utf-8")
        project_root = Path(__file__).resolve().parents[3]
        data_root = os.environ.get(
            "SOLAR_DATA_ROOT",
            str(project_root / "data"),
        )
        output_root = os.environ.get(
            "SOLAR_OUTPUT_ROOT",
            str(project_root / "outputs"),
        )
        raw_data_root = os.environ.get("RAW_DATA_ROOT")
        text = text.replace("${data_root}", data_root)
        text = text.replace("${output_root}", output_root)
        text = text.replace("${raw_data_root}", raw_data_root or "")
        raw = yaml.safe_load(text) or {}
        return dataset_build_config_from_dict(raw, scale_name=scale_name)


def dataset_build_config_from_dict(raw: dict[str, Any], *, scale_name: str | None = None) -> DatasetBuildConfig:
    missing = [section for section in _REQUIRED_SECTIONS if section not in raw]
    if missing:
        raise KeyError(f"Dataset build config missing required sections: {missing}")

    resolved_scale = scale_name or str(raw.get("project", {}).get("scale") or "day_ahead")
    if resolved_scale not in _SUPPORTED_SCALES:
        raise ValueError(f"Unsupported scale '{resolved_scale}'. Must be one of: {sorted(_SUPPORTED_SCALES)}")

    site_name = str(raw.get("project", {}).get("name") or raw.get("site", {}).get("name") or "")
    return DatasetBuildConfig(site_name=site_name, scale_name=resolved_scale, raw=dict(raw))
