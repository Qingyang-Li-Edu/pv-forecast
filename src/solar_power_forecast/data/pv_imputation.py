"""Explicit, bounded linear interpolation for standardised PV inputs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd


_PV_COLUMNS = ("timestamp", "pv_power_kw")


def sha256_file(path: str | Path) -> str:
    """Return a stable SHA-256 for a local data artifact."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def materialize_linear_pv(
    source_path: str | Path,
    output_path: str | Path,
    *,
    max_gap_minutes: int,
    frequency: str = "1min",
) -> dict[str, Any]:
    """Create a marked PV derivative without modifying the source observation file.

    Only internal missing runs no longer than ``max_gap_minutes`` are filled.
    Long outages and either end of the source series remain missing so that a
    continuous-looking file never hides unavailable measurements.
    """
    if max_gap_minutes < 1:
        raise ValueError("max_gap_minutes must be at least 1")

    source = Path(source_path)
    output = Path(output_path)
    if not source.is_file():
        raise FileNotFoundError(f"PV source does not exist: {source}")

    raw = pd.read_csv(source)
    missing_columns = sorted(set(_PV_COLUMNS) - set(raw.columns))
    if missing_columns:
        raise KeyError(f"PV source is missing columns: {missing_columns}")
    raw = raw.loc[:, _PV_COLUMNS].copy()
    raw["timestamp"] = pd.to_datetime(raw["timestamp"], errors="raise")
    raw["pv_power_kw"] = pd.to_numeric(raw["pv_power_kw"], errors="coerce")
    raw = (
        raw.groupby("timestamp", as_index=True, sort=True)["pv_power_kw"]
        .mean()
        .sort_index()
    )
    if raw.empty:
        raise ValueError("PV source contains no timestamp rows")

    timeline = pd.date_range(raw.index.min(), raw.index.max(), freq=frequency)
    observed = raw.reindex(timeline).rename("pv_power_kw_observed")
    missing = observed.isna()
    run_id = missing.ne(missing.shift(fill_value=False)).cumsum()
    run_length = missing.groupby(run_id).transform("sum")
    candidate = observed.interpolate(method="time", limit_area="inside")
    is_interpolated = missing & run_length.le(max_gap_minutes) & candidate.notna()
    repaired = observed.copy()
    repaired.loc[is_interpolated] = candidate.loc[is_interpolated]

    gap_minutes = pd.Series(0, index=timeline, dtype="int32")
    gap_minutes.loc[is_interpolated] = run_length.loc[is_interpolated].astype("int32")
    frame = pd.DataFrame(
        {
            "timestamp": timeline,
            "pv_power_kw": repaired.to_numpy(),
            "pv_power_kw_observed": observed.to_numpy(),
            "pv_is_interpolated": is_interpolated.astype("int8").to_numpy(),
            "pv_interpolation_gap_minutes": gap_minutes.to_numpy(),
        }
    )

    interpolated_ranges = _ranges(is_interpolated, gap_minutes)
    unfilled_ranges = _ranges(repaired.isna(), run_length.astype("int32"))
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(f"{output.suffix}.tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(output)

    metadata_path = output.with_suffix(".meta.json")
    metadata = {
        "artifact": "pv_linear",
        "version": 1,
        "source_path": str(source),
        "source_sha256": sha256_file(source),
        "output_path": str(output),
        "output_sha256": sha256_file(output),
        "method": "time_linear",
        "frequency": frequency,
        "fill_scope": "internal_missing_runs_only",
        "max_gap_minutes": int(max_gap_minutes),
        "data_quality_notice": {
            "contains_synthetic_values": True,
            "source_observations_preserved": True,
            "synthetic_value_flag": "pv_is_interpolated",
            "formal_score_target_policy": "observed_only",
            "all_target_score_role": "coverage_diagnostic",
        },
        "summary": {
            "input_rows": int(len(raw)),
            "output_rows": int(len(frame)),
            "observed_rows": int(observed.notna().sum()),
            "interpolated_rows": int(is_interpolated.sum()),
            "unfilled_missing_rows": int(repaired.isna().sum()),
            "interpolated_block_count": len(interpolated_ranges),
            "unfilled_missing_block_count": len(unfilled_ranges),
        },
        "interpolated_ranges": interpolated_ranges,
        "unfilled_missing_ranges": unfilled_ranges,
    }
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return metadata


def pv_imputation_provenance(path: str | Path) -> dict[str, Any]:
    """Return compact PV provenance suitable for a dataset build manifest."""
    pv_path = Path(path)
    metadata_path = pv_path.with_suffix(".meta.json")
    base: dict[str, Any] = {
        "pv_path": str(pv_path),
        "pv_sha256": sha256_file(pv_path),
        "metadata_path": str(metadata_path) if metadata_path.is_file() else None,
        "metadata_sha256": sha256_file(metadata_path) if metadata_path.is_file() else None,
        "status": "not_applied",
    }
    if not metadata_path.is_file():
        return base
    payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    if payload.get("artifact") != "pv_linear":
        return base
    summary = payload.get("summary") or {}
    base.update(
        {
            "status": "applied",
            "method": payload.get("method"),
            "frequency": payload.get("frequency"),
            "fill_scope": payload.get("fill_scope"),
            "max_gap_minutes": payload.get("max_gap_minutes"),
            "source_path": payload.get("source_path"),
            "source_sha256": payload.get("source_sha256"),
            "interpolated_rows": int(summary.get("interpolated_rows", 0)),
            "unfilled_missing_rows": int(summary.get("unfilled_missing_rows", 0)),
            "data_quality_notice": payload.get("data_quality_notice", {}),
        }
    )
    return base


def dataset_pv_imputation_summary(
    frame: pd.DataFrame,
    *,
    provenance: dict[str, Any],
) -> dict[str, Any]:
    """Summarise marked issue and target rows without making them model features."""
    out = dict(provenance)
    target = _binary_series(frame, "is_interpolated_target")
    issue = _binary_series(frame, "is_interpolated_issue")
    out["target_contains_linear_interpolation"] = bool(target.any())
    out["dataset_rows"] = int(len(frame))
    out["interpolated_target_rows"] = int(target.sum())
    out["interpolated_issue_rows"] = int(issue.sum())
    out["score_disclosure"] = {
        "formal_target_population": "observed_only",
        "all_target_metrics_role": "coverage_diagnostic",
        "target_flag_column": "is_interpolated_target",
    }
    out["splits"] = {
        str(split): {
            "rows": int(len(group)),
            "interpolated_target_rows": int(_binary_series(group, "is_interpolated_target").sum()),
            "interpolated_issue_rows": int(_binary_series(group, "is_interpolated_issue").sum()),
        }
        for split, group in frame.groupby("split", dropna=False, sort=True)
    }
    return out


def _ranges(mask: pd.Series, lengths: pd.Series) -> list[dict[str, Any]]:
    """Return inclusive timestamp ranges for a Boolean minute-grid mask."""
    if not mask.any():
        return []
    runs = mask.ne(mask.shift(fill_value=False)).cumsum()
    ranges: list[dict[str, Any]] = []
    for _, group in pd.DataFrame(
        {"selected": mask, "gap_minutes": lengths}, index=mask.index
    ).loc[mask].groupby(runs[mask], sort=True):
        ranges.append(
            {
                "start": pd.Timestamp(group.index.min()).isoformat(),
                "end": pd.Timestamp(group.index.max()).isoformat(),
                "minutes": int(len(group)),
                "source_gap_minutes": int(group["gap_minutes"].iloc[0]),
            }
        )
    return ranges


def _binary_series(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(False, index=frame.index, dtype="bool")
    return pd.to_numeric(frame[column], errors="coerce").fillna(0).astype("int8").astype(bool)
