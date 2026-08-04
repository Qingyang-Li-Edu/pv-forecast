"""Merge Stanford yearly PV CSVs into a single standardised CSV."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)


def ingest_stanford_pv(
    cfg: dict,
    *,
    data_root: Path | None = None,
) -> dict:
    """Merge yearly Stanford PV CSVs → ``pv_all.csv``.

    Returns summary statistics dict.
    """
    raw_root = Path(cfg["raw_data"]["root"])
    pv_cfg = cfg["raw_data"]["pv"]
    pv_dir = raw_root / pv_cfg["path"]
    files = pv_cfg.get("files", [])
    col_map = pv_cfg.get("source_columns", {})
    ts_col = col_map.get("timestamp", "Date")
    pw_col = col_map.get("power", "Huang_E4102_kW")

    if data_root is None:
        data_root = Path.cwd() / "data"
    output_rel = cfg["output"]["pv"]
    dst = data_root / output_rel
    dst.parent.mkdir(parents=True, exist_ok=True)

    src_files = [pv_dir / f for f in files]
    missing = [f for f in src_files if not f.exists()]
    if missing:
        log.error("Stanford PV files missing: %s", missing)
        return {"error": f"missing files: {missing}"}

    frames: list[pd.DataFrame] = []
    for f in src_files:
        df = pd.read_csv(f)
        frames.append(df)
        log.info("Read %s: %d rows", f.name, len(df))

    merged = pd.concat(frames, ignore_index=True)
    merged = merged.rename(columns={ts_col: "timestamp", pw_col: "pv_power_kw"})
    merged = merged[["timestamp", "pv_power_kw"]].copy()
    merged["timestamp"] = pd.to_datetime(merged["timestamp"], errors="coerce")
    merged["pv_power_kw"] = pd.to_numeric(merged["pv_power_kw"], errors="coerce")
    merged = merged.dropna(subset=["timestamp", "pv_power_kw"])
    merged["pv_power_kw"] = merged["pv_power_kw"].clip(lower=0)
    merged = (
        merged.groupby("timestamp", as_index=False)["pv_power_kw"]
        .mean()
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    time_cfg = cfg.get("time", {})
    start_date = time_cfg.get("start")
    end_date = time_cfg.get("end")
    if start_date:
        merged = merged.loc[
            merged["timestamp"].dt.date >= pd.Timestamp(start_date).date()
        ]
    if end_date:
        merged = merged.loc[
            merged["timestamp"].dt.date <= pd.Timestamp(end_date).date()
        ]
    merged = merged.reset_index(drop=True)

    merged.to_csv(dst, index=False)
    log.info("Wrote %d rows to %s", len(merged), dst)

    dates = merged["timestamp"].dt.date.unique()
    return {
        "rows": len(merged),
        "days": len(dates),
        "start": str(min(dates)),
        "end": str(max(dates)),
        "new_dates": [],
        "path": str(dst),
    }
