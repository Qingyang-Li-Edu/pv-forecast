"""Data pipeline orchestrator: Ingest → (Enrich) → (Build).

Reads an ingest YAML config, resolves ``${RAW_DATA_ROOT}`` from the
environment, and runs the three pipeline stages in sequence.
"""

from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path
from typing import Any

import yaml

from solar_power_forecast.data.ingest.hangyan_pv import ingest_hangyan_pv
from solar_power_forecast.data.pv_imputation import materialize_linear_pv
from solar_power_forecast.data.ingest.report import (
    log_ingest_summary,
    write_json_summary,
)
from solar_power_forecast.data.ingest.stanford_pv import ingest_stanford_pv
from solar_power_forecast.data.ingest.weather_labels import generate_weather_labels

log = logging.getLogger(__name__)


def load_ingest_config(path: str | Path) -> dict[str, Any]:
    """Load and resolve an ingest YAML config."""
    text = Path(path).read_text(encoding="utf-8")
    raw_data_root = os.environ.get("RAW_DATA_ROOT", "")
    text = text.replace("${RAW_DATA_ROOT}", raw_data_root)
    cfg = yaml.safe_load(text) or {}

    if not cfg.get("raw_data", {}).get("root"):
        raise ValueError(
            "raw_data.root is empty.  Set the RAW_DATA_ROOT environment variable "
            "or hardcode a path in the config YAML."
        )
    return cfg


def _resolve_data_root() -> Path:
    project_root = Path(__file__).resolve().parents[3]
    return Path(os.environ.get("SOLAR_DATA_ROOT", str(project_root / "data")))


def _copy_weather(cfg: dict, data_root: Path) -> dict:
    """Copy weather CSV from raw source if it exists."""
    raw_root = Path(cfg["raw_data"]["root"])
    existing = cfg["raw_data"].get("weather", {}).get("existing_path")
    output_rel = cfg["output"]["weather"]
    dst = data_root / output_rel
    dst.parent.mkdir(parents=True, exist_ok=True)

    if dst.exists():
        import pandas as pd
        rows = len(pd.read_csv(dst))
        log.info("Weather CSV already exists: %s (%d rows)", dst, rows)
        return {"rows": rows, "path": str(dst)}

    if existing:
        src = raw_root / existing
        if src.exists():
            shutil.copy2(src, dst)
            import pandas as pd
            rows = len(pd.read_csv(dst))
            log.info("Copied weather: %s → %s (%d rows)", src, dst, rows)
            return {"rows": rows, "path": str(dst)}
        log.warning("Weather source not found: %s", src)

    log.info("No weather data available. Use `solar-forecast fetch-weather` to download.")
    return {"rows": 0, "path": str(dst)}


def run_ingest(
    cfg: dict,
    *,
    batch_path: Path | None = None,
    data_root: Path | None = None,
) -> dict:
    """Execute Stage 1 (Ingest) for a single site.

    Returns a summary dict with per-step results.
    """
    if data_root is None:
        data_root = _resolve_data_root()

    site = cfg["project"]["site"]
    pv_type = cfg["raw_data"]["pv"]["type"]

    log.info("=== Ingest: %s ===", site)

    if pv_type == "algo_log_archives":
        pv_result = ingest_hangyan_pv(cfg, batch_path=batch_path, data_root=data_root)
    elif pv_type == "yearly_csv":
        pv_result = ingest_stanford_pv(cfg, data_root=data_root)
    else:
        raise ValueError(f"Unknown pv type: {pv_type}")

    weather_result = _copy_weather(cfg, data_root)
    labels_result = generate_weather_labels(cfg, data_root=data_root)

    interpolation_result: dict[str, Any] = {"status": "not_configured"}
    interpolation_cfg = cfg.get("pv_interpolation") or {}
    if interpolation_cfg.get("enabled", False):
        source_rel = str(interpolation_cfg.get("source", cfg["output"]["pv"]))
        output_rel = str(interpolation_cfg.get("output", ""))
        if not output_rel:
            raise ValueError("pv_interpolation.output is required when interpolation is enabled")
        interpolation_result = materialize_linear_pv(
            data_root / source_rel,
            data_root / output_rel,
            max_gap_minutes=int(interpolation_cfg.get("max_gap_minutes", 15)),
            frequency=str(interpolation_cfg.get("frequency", "1min")),
        )

    ingest_summary = {
        "pv": pv_result,
        "weather": weather_result,
        "weather_labels": labels_result,
        "pv_interpolation": interpolation_result,
    }

    log_ingest_summary(pv_result, weather_result, labels_result)

    summary_dir = data_root.parent / cfg["output"].get("summary_dir", "outputs")
    write_json_summary(site, ingest_summary, output_dir=summary_dir)

    return ingest_summary


def run_pipeline(
    ingest_config_path: str | Path,
    *,
    batch_path: Path | None = None,
    build_config_paths: list[str | Path] | None = None,
) -> dict:
    """Run the full data pipeline: Ingest → Build.

    Stage 2 (Enrich) modules are invoked internally by the builders,
    so there is no separate Enrich step here.
    """
    cfg = load_ingest_config(ingest_config_path)
    data_root = _resolve_data_root()
    ingest_result = run_ingest(cfg, batch_path=batch_path, data_root=data_root)

    build_results: list[dict] = []
    if build_config_paths:
        from solar_power_forecast.configs import DatasetBuildConfig
        from solar_power_forecast.data import build_day_ahead_dataset, build_ultra_short_dataset

        for bp in build_config_paths:
            build_cfg = DatasetBuildConfig.from_yaml(bp)
            if build_cfg.scale_name in {"single_point", "ultra_short"}:
                out = build_ultra_short_dataset(build_cfg.raw)
            else:
                out = build_day_ahead_dataset(build_cfg.raw)
            build_results.append({"name": build_cfg.scale_name, **out})

    return {
        "ingest": ingest_result,
        "build": build_results,
    }
