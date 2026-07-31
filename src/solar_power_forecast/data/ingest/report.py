"""Pipeline reporting: console log + JSON summary file."""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path

log = logging.getLogger(__name__)


def log_ingest_summary(pv: dict, weather: dict, labels: dict) -> None:
    """Print a concise ingest summary to the console."""
    if pv.get("rows"):
        log.info(
            "[Ingest] PV: %d days, %d rows, range %s ~ %s",
            pv.get("days", 0), pv["rows"], pv.get("start", "?"), pv.get("end", "?"),
        )
        if pv.get("new_dates"):
            nd = pv["new_dates"]
            log.info("[Ingest] PV: new dates added: %s ~ %s (+%d days)", nd[0], nd[-1], len(nd))
    else:
        log.info("[Ingest] PV: no data")

    if weather.get("rows"):
        log.info("[Ingest] Weather: %d rows", weather["rows"])

    if labels.get("days"):
        log.info(
            "[Ingest] Weather labels: %d days — sunny:%d cloudy:%d overcast:%d",
            labels["days"], labels.get("sunny", 0), labels.get("cloudy", 0), labels.get("overcast", 0),
        )

def log_build_summary(build_results: list[dict]) -> None:
    """Print build-stage summary to the console."""
    for r in build_results:
        name = r.get("name", "?")
        log.info(
            "[Build] %s: train=%s val=%s test=%s samples",
            name, r.get("train", "?"), r.get("val", "?"), r.get("test", "?"),
        )


def write_json_summary(
    site: str,
    ingest: dict,
    build: list[dict] | None = None,
    *,
    output_dir: Path,
) -> Path:
    """Write a structured JSON summary of the pipeline run."""
    output_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = output_dir / f"pipeline_summary_{site}_{ts}.json"

    summary = {
        "site": site,
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "stages": {
            "ingest": ingest,
        },
    }
    if build:
        summary["stages"]["build"] = {"datasets": build}

    path.write_text(json.dumps(summary, indent=2, default=str, ensure_ascii=False))
    log.info("Summary written to %s", path)
    return path
