"""Generate auditable static HTML reports for a published model candidate."""

from __future__ import annotations

from datetime import datetime, timezone
from html import escape
import json
import math
from pathlib import Path
import shutil
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from solar_power_forecast.evaluation.metrics import east_china_lambda, rmse


SITES = ("hangyan", "stanford")
SCALES = ("single_point", "ultra_short", "day_ahead", "short_term", "medium_term")
_LONG_NWP_SCALES = frozenset({"day_ahead", "short_term", "medium_term"})

_WEATHER_SOURCE_NOTE = (
    "weather_obs.csv 由 Open-Meteo Historical Weather API 获取；"
    "weather_nwp.csv 由 Open-Meteo Historical Forecast API 的 ecmwf_ifs 获取。"
    "项目人工来源验收确认：请求链路没有将未来观测写入当前 NWP 输入。"
    "两类请求独立执行；两份文件的数值或字节相同，单独不能作为数据泄露证据。"
)
_NWP_TEMPORAL_UNVERIFIED_NOTE = (
    "当前候选未提供逐发报 NWP 版本记录。缺少 issue_time、forecast_run_time、"
    "lead_minutes 和 model 的联合可追溯信息，无法证明每个目标时刻的 NWP 在对应发报时刻已可得。"
)
_NWP_TEMPORAL_VERIFIED_NOTE = "逐发报 NWP 版本记录已通过时序可得性验收。"

SITE_LABELS = {
    "hangyan": "杭研站",
    "stanford": "Stanford 站",
}

SITE_TIMEZONES = {
    "hangyan": "Asia/Shanghai",
    "stanford": "America/Los_Angeles",
}

SCALE_LABELS = {
    "single_point": "单点",
    "ultra_short": "超短期",
    "day_ahead": "日前",
    "short_term": "短期",
    "medium_term": "中期",
}

SCALE_WINDOWS = {
    "single_point": "1 / 2 / 5 / 15 分钟",
    "ultra_short": "15 分钟至 4 小时",
    "day_ahead": "24 小时",
    "short_term": "72 小时",
    "medium_term": "240 小时",
}

_RECORD_COLUMNS = {
    "issue_time",
    "target_time",
    "horizon_min",
    "target",
    "pred_power",
    "pred_p10",
    "pred_p90",
    "is_generation_time",
}
_KEY_COLUMNS = ["issue_time", "target_time", "horizon_min"]
_LEGACY_NEAR_SCALES = {"single_point", "ultra_short"}
_EPSILON = 1e-6

_GREEN = "#15803d"
_AMBER = "#b45309"
_RED = "#b91c1c"
_TEAL = "#0c4a6e"
_INK = "#0f172a"
_MUTED = "#475569"
_P10_P90 = "#93c5fd"
_PREDICTION = "#b91c1c"
_ACTUAL = "#111827"

_MATRIX_BACKGROUNDS = {
    "green": "#ffffff",
    "amber": "#ffffff",
    "red": "#ffffff",
    "neutral": "#ffffff",
}

_REPORT_ASSET_SOURCE = Path(__file__).resolve().parent / "assets"
_STATIC_REPORT_ASSETS = {
    "stylesheet": ("report.css", "report.css"),
    "script": ("report.js", "report.js"),
    "cloud_bg": ("cloud_v2.jpg", "cloud.jpg"),
    "bg_attribution": ("ATTRIBUTION.md", "cloud-attribution.md"),
}


def generate_candidate_reports(
    *,
    run_id: str,
    output_root: str | Path = "outputs",
    report_root: str | Path | None = None,
    legacy_root: str | Path = "archive/legacy/2026-07-29_pre_retrain/pipeline_run/outputs/lightgbm",
) -> dict[str, dict[str, Path]]:
    """Generate both station reports for one explicit candidate run."""
    if not run_id.strip():
        raise ValueError("Report generation requires a non-empty run_id")

    output_root = Path(output_root)
    current_pointer = _resolve_current_pointer(output_root=output_root, run_id=run_id)

    resolved_report_root = (
        Path(report_root)
        if report_root is not None
        else output_root / "reports" / run_id
    )
    return {
        site: generate_site_report(
            run_id=run_id,
            site=site,
            output_root=output_root,
            report_root=resolved_report_root,
            legacy_root=legacy_root,
            current_pointer=current_pointer,
        )
        for site in SITES
    }


def generate_site_report(
    *,
    run_id: str,
    site: str,
    output_root: str | Path = "outputs",
    report_root: str | Path | None = None,
    legacy_root: str | Path = "archive/legacy/2026-07-29_pre_retrain/pipeline_run/outputs/lightgbm",
    current_pointer: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """Generate one station report and return its stable artifact paths."""
    if site not in SITES:
        raise ValueError(f"Unsupported report site: {site}")
    if not run_id.strip():
        raise ValueError("Report generation requires a non-empty run_id")

    output_root = Path(output_root)
    candidate_root = output_root / "candidates" / run_id
    if not candidate_root.is_dir():
        raise FileNotFoundError(f"Candidate run does not exist: {candidate_root}")

    if current_pointer is None:
        current_pointer = _resolve_current_pointer(output_root=output_root, run_id=run_id)
    elif current_pointer.get("run_id") != run_id:
        raise ValueError(
            "Current model pointer does not match requested report run: "
            f"current={current_pointer.get('run_id')!r}, requested={run_id!r}"
        )

    base_report_root = (
        Path(report_root)
        if report_root is not None
        else output_root / "reports" / run_id
    )
    report_dir = base_report_root / site
    assets_dir = report_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    _remove_obsolete_report_assets(assets_dir)

    verification = _read_json(candidate_root / "evaluation" / "candidate_verification.json")
    records_by_scale: dict[str, pd.DataFrame] = {}
    metrics_by_scale: dict[str, dict[str, Any]] = {}
    manifests_by_scale: dict[str, dict[str, Any]] = {}
    source_paths: dict[str, dict[str, str]] = {}
    for scale in SCALES:
        package_dir = candidate_root / "lightgbm" / scale / site
        record_path = package_dir / "artifacts" / "prediction_records.parquet"
        metrics_path = package_dir / "artifacts" / "metrics.json"
        manifest_path = package_dir / "model" / "model_manifest.json"
        records_by_scale[scale] = _load_prediction_records(record_path)
        metrics_by_scale[scale] = _read_json(metrics_path)
        manifests_by_scale[scale] = _read_json(manifest_path)
        source_paths[scale] = {
            "prediction_records": record_path.as_posix(),
            "metrics": metrics_path.as_posix(),
            "model_manifest": manifest_path.as_posix(),
        }

    common_test_path = candidate_root / "evaluation" / site / "common_test_metrics.json"
    common_test = _read_json(common_test_path)
    capacity_kw = _site_capacity(records_by_scale, manifests_by_scale)
    test_start, test_end = _test_window(records_by_scale.values())
    parity_by_scale = _parity_by_scale(verification, site=site)
    temporal_by_scale = _temporal_contract_by_scale(
        verification,
        site=site,
        manifests_by_scale=manifests_by_scale,
    )
    scale_summaries = {
        scale: _scale_summary(
            scale=scale,
            metrics=metrics_by_scale[scale],
            manifest=manifests_by_scale[scale],
            parity=parity_by_scale.get(scale, {}),
            temporal=temporal_by_scale.get(scale, {}),
        )
        for scale in SCALES
    }
    release_qualification = _release_qualification(verification, scale_summaries)
    report_context = _report_context(current_pointer=current_pointer)
    daily_latest = {
        scale: _daily_latest_summary(records, capacity_kw=capacity_kw)
        for scale, records in records_by_scale.items()
    }
    comparisons = {
        scale: _legacy_comparison(
            current=records_by_scale[scale],
            legacy_path=Path(legacy_root) / scale / site / "artifacts" / "forecast.parquet",
            site=site,
            scale=scale,
            capacity_kw=capacity_kw,
        )
        for scale in SCALES
    }

    assets = _generate_site_charts(
        site=site,
        candidate_root=candidate_root / "lightgbm",
        records_by_scale=records_by_scale,
        metrics_by_scale=metrics_by_scale,
        common_test=common_test,
        capacity_kw=capacity_kw,
        assets_dir=assets_dir,
    )
    assets.update(_copy_static_report_assets(assets_dir))
    assets["curves"] = _generate_curve_assets(
        records_by_scale=records_by_scale,
        manifests_by_scale=manifests_by_scale,
        assets_dir=assets_dir,
    )
    report_data = {
        "schema_version": 2,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "site": site,
        "site_label": SITE_LABELS[site],
        "site_timezone": SITE_TIMEZONES[site],
        "capacity_kw": capacity_kw,
        "test_window": {"start": test_start, "end": test_end, "days": _inclusive_days(test_start, test_end)},
        "model_pointer": current_pointer,
        "report_context": report_context,
        "release_qualification": release_qualification,
        "source_paths": {
            "candidate_verification": (candidate_root / "evaluation" / "candidate_verification.json").as_posix(),
            "common_test": common_test_path.as_posix(),
            "legacy_root": Path(legacy_root).as_posix(),
            "scales": source_paths,
        },
        "scale_summaries": scale_summaries,
        "common_test": common_test,
        "comparisons": comparisons,
        "daily_latest": daily_latest,
        "assets": assets,
        "report_contract": {
            "daily_matrix_selection": "latest_available_issue_per_target_time",
            "daily_matrix_note": "The daily matrix is a diagnostic view and does not replace East China batch aggregation.",
            "interval_note": "P10-P90 is displayed for interpretation only and is not a release threshold.",
            "weather_source_note": _WEATHER_SOURCE_NOTE,
            "nwp_temporal_unverified_note": _NWP_TEMPORAL_UNVERIFIED_NOTE,
        },
    }
    report_data = _json_safe(report_data)
    report_data_path = report_dir / "report_data.json"
    _write_json(report_data_path, report_data)
    report_data_script_path = report_dir / "report_data.js"
    _write_javascript_assignment(
        report_data_script_path,
        target="window.TIANYANYUN_REPORT_DATA",
        payload=report_data,
    )
    html_path = report_dir / "index.html"
    html_path.write_text(
        _render_report_html(
            report_data=report_data,
            report_data_filename=report_data_path.name,
            report_data_script_filename=report_data_script_path.name,
        ),
        encoding="utf-8",
    )
    return {
        "html": html_path,
        "data": report_data_path,
        "assets": assets_dir,
    }


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required report input is missing: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Required report input is not valid JSON: {path}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"Required report input must be a JSON object: {path}")
    return payload


def _resolve_current_pointer(*, output_root: Path, run_id: str) -> dict[str, Any] | None:
    current_path = output_root / "models" / "current.json"
    if not current_path.is_file():
        return None
    current_pointer = _read_json(current_path)
    if current_pointer.get("run_id") != run_id:
        raise ValueError(
            "Current model pointer does not match requested report run: "
            f"current={current_pointer.get('run_id')!r}, requested={run_id!r}"
        )
    return current_pointer


def _report_context(*, current_pointer: dict[str, Any] | None) -> dict[str, str]:
    if current_pointer is not None:
        return {
            "mode": "current_candidate",
            "label": "当前模型指针候选",
            "note": "当前模型指针指向本候选；报告仍以候选验收状态为准。",
        }
    return {
        "mode": "offline_candidate_diagnostic",
        "label": "离线候选诊断",
        "note": "未检测到当前模型指针。本报告仅读取指定候选的已有产物，不创建或修改模型指针。",
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    temporary.replace(path)


def _write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def _compact_json(payload: Any) -> str:
    return json.dumps(
        _json_safe(payload),
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )


def _write_javascript_assignment(path: Path, *, target: str, payload: Any) -> None:
    _write_text(path, f"{target} = {_compact_json(payload)};\n")


def _copy_static_report_assets(assets_dir: Path) -> dict[str, str]:
    references: dict[str, str] = {}
    for key, (source_name, target_name) in _STATIC_REPORT_ASSETS.items():
        source = _REPORT_ASSET_SOURCE / source_name
        if not source.is_file():
            raise FileNotFoundError(f"Required static report asset is missing: {source}")
        target = assets_dir / target_name
        shutil.copy2(source, target)
        references[key] = f"assets/{target_name}"
    return references


def _remove_obsolete_report_assets(assets_dir: Path) -> None:
    """Keep regenerated reports free of retired representative-curve images."""
    for path in assets_dir.glob("case_*.png"):
        path.unlink()


def _load_prediction_records(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Prediction records are missing: {path}")
    frame = pd.read_parquet(path)
    missing = sorted(_RECORD_COLUMNS - set(frame.columns))
    if missing:
        raise KeyError(f"Prediction records missing columns at {path}: {missing}")
    if frame.empty:
        raise ValueError(f"Prediction records are empty: {path}")
    result = frame.copy()
    result["issue_time"] = pd.to_datetime(result["issue_time"], errors="raise")
    result["target_time"] = pd.to_datetime(result["target_time"], errors="raise")
    result["horizon_min"] = pd.to_numeric(result["horizon_min"], errors="raise").astype("int64")
    for column in ("target", "pred_power", "pred_p10", "pred_p90"):
        result[column] = pd.to_numeric(result[column], errors="raise").astype("float64")
    result["is_generation_time"] = result["is_generation_time"].astype(bool)
    if result.duplicated(_KEY_COLUMNS).any():
        raise ValueError(f"Prediction records contain duplicate forecast keys: {path}")
    return result.sort_values(["target_time", "issue_time", "horizon_min"]).reset_index(drop=True)


def _site_capacity(
    records_by_scale: dict[str, pd.DataFrame],
    manifests_by_scale: dict[str, dict[str, Any]],
) -> float:
    capacities: list[float] = []
    for scale, records in records_by_scale.items():
        if "pn_kw" in records.columns:
            values = pd.to_numeric(records["pn_kw"], errors="coerce").dropna().unique()
            capacities.extend(float(value) for value in values)
        manifest_value = manifests_by_scale[scale].get("capacity_kw")
        if manifest_value is not None:
            capacities.append(float(manifest_value))
    finite = [value for value in capacities if np.isfinite(value) and value > 0]
    if not finite or not np.allclose(finite, finite[0], rtol=0.0, atol=1e-9):
        raise ValueError(f"Report inputs use inconsistent or invalid capacity_kw values: {finite}")
    return float(finite[0])


def _test_window(frames: Iterable[pd.DataFrame]) -> tuple[str, str]:
    target_times = pd.concat([frame["target_time"] for frame in frames], ignore_index=True)
    return (
        pd.Timestamp(target_times.min()).strftime("%Y-%m-%d"),
        pd.Timestamp(target_times.max()).strftime("%Y-%m-%d"),
    )


def _inclusive_days(start: str, end: str) -> int:
    return int((pd.Timestamp(end) - pd.Timestamp(start)).days + 1)


def _parity_by_scale(verification: dict[str, Any], *, site: str) -> dict[str, dict[str, Any]]:
    packages = verification.get("packages")
    if not isinstance(packages, list):
        return {}
    result: dict[str, dict[str, Any]] = {}
    for package in packages:
        if not isinstance(package, dict) or package.get("site") != site:
            continue
        scale = package.get("scale")
        checks = package.get("checks")
        if isinstance(scale, str) and isinstance(checks, dict):
            parity = checks.get("online_offline_parity")
            result[scale] = parity if isinstance(parity, dict) else {}
    return result


def _temporal_contract_by_scale(
    verification: dict[str, Any],
    *,
    site: str,
    manifests_by_scale: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Expose issued-NWP readiness without inferring leakage from equal CSVs."""
    packages = verification.get("packages")
    package_checks: dict[str, dict[str, Any]] = {}
    if isinstance(packages, list):
        for package in packages:
            if not isinstance(package, dict) or package.get("site") != site:
                continue
            scale = package.get("scale")
            checks = package.get("checks")
            if isinstance(scale, str) and isinstance(checks, dict):
                check = checks.get("nwp_input_contract", checks.get("nwp_temporal_contract"))
                if isinstance(check, dict):
                    package_checks[scale] = check

    result: dict[str, dict[str, Any]] = {}
    for scale in SCALES:
        manifest = manifests_by_scale.get(scale) or {}
        required_features = manifest.get("required_feature_columns") or []
        uses_nwp = scale in _LONG_NWP_SCALES and any(
            str(feature).startswith("nwp_") for feature in required_features
        )
        if not uses_nwp:
            result[scale] = {"status": "not_required", "required": False, "note": "本尺度不使用逐发报 NWP。"}
            continue
        check = package_checks.get(scale)
        if isinstance(check, dict):
            result[scale] = {
                "status": "verified" if check.get("ok") else "unverified",
                "required": True,
                "note": (
                    _NWP_TEMPORAL_VERIFIED_NOTE
                    if check.get("ok")
                    else _NWP_TEMPORAL_UNVERIFIED_NOTE
                ),
            }
            continue
        result[scale] = {
            "status": "unverified",
            "required": True,
            "note": _NWP_TEMPORAL_UNVERIFIED_NOTE,
        }
    return result


def _release_qualification(
    verification: dict[str, Any],
    scale_summaries: dict[str, dict[str, Any]],
) -> dict[str, str]:
    unverified = [
        str(summary.get("label") or scale)
        for scale, summary in scale_summaries.items()
        if (summary.get("temporal_availability") or {}).get("status") == "unverified"
    ]
    if unverified:
        return {
            "status": "nwp_temporal_unverified",
            "label": "长时域时序待验收",
            "note": (
                f"{', '.join(unverified)} 使用 NWP 特征，但当前记录缺少逐发报可得性证据。"
                "相关成绩仅作离线回放诊断，不能作为正式线上性能结论。"
            ),
        }
    if verification.get("status") == "passed":
        return {
            "status": "release_verified",
            "label": "发布验收通过",
            "note": "十个模型包已通过当前发布验收。",
        }
    return {
        "status": "verification_incomplete",
        "label": "候选验收未完成",
        "note": "当前候选缺少完整验收记录。",
    }


def _scale_summary(
    *,
    scale: str,
    metrics: dict[str, Any],
    manifest: dict[str, Any],
    parity: dict[str, Any],
    temporal: dict[str, Any],
) -> dict[str, Any]:
    regional = metrics.get("east_china_rule")
    latest = metrics.get("latest_available")
    raw = metrics.get("raw_generation_time")
    if not isinstance(regional, dict):
        regional = {}
    if not isinstance(latest, dict):
        latest = {}
    if not isinstance(raw, dict):
        raw = {}
    return {
        "scale": scale,
        "label": SCALE_LABELS[scale],
        "window": SCALE_WINDOWS[scale],
        "architecture": manifest.get("architecture"),
        "prediction_length": manifest.get("prediction_length"),
        "feature_count": len(manifest.get("required_feature_columns") or []),
        "raw_generation_time": raw,
        "east_china": {
            "status": regional.get("status"),
            "selection": regional.get("selection"),
            "summary": regional.get("summary") if isinstance(regional.get("summary"), dict) else {},
            "coverage": regional.get("coverage") if isinstance(regional.get("coverage"), dict) else {},
        },
        "latest_available": latest.get("summary") if isinstance(latest.get("summary"), dict) else {},
        "horizon_curve": metrics.get("horizon_curve") if isinstance(metrics.get("horizon_curve"), list) else [],
        "medium_term_coverage_audit": (
            metrics.get("medium_term_coverage_audit")
            if isinstance(metrics.get("medium_term_coverage_audit"), dict)
            else {}
        ),
        "parity": parity,
        "temporal_availability": temporal,
    }


def _latest_available(records: pd.DataFrame) -> pd.DataFrame:
    return (
        records.sort_values(["target_time", "issue_time", "horizon_min"])
        .groupby("target_time", sort=True, as_index=False)
        .tail(1)
        .sort_values("target_time")
        .reset_index(drop=True)
    )


def _daily_latest_summary(records: pd.DataFrame, *, capacity_kw: float) -> list[dict[str, Any]]:
    selected = _latest_available(records)
    rows: list[dict[str, Any]] = []
    for date, group in selected.groupby(selected["target_time"].dt.strftime("%Y-%m-%d"), sort=True):
        generation = group.loc[group["is_generation_time"]]
        actual = generation["target"].to_numpy(dtype=np.float64)
        prediction = generation["pred_power"].to_numpy(dtype=np.float64)
        coverage = (
            float(
                np.mean(
                    (generation["target"].to_numpy(dtype=np.float64) >= generation["pred_p10"].to_numpy(dtype=np.float64))
                    & (generation["target"].to_numpy(dtype=np.float64) <= generation["pred_p90"].to_numpy(dtype=np.float64))
                )
            )
            if len(generation)
            else float("nan")
        )
        accuracy = east_china_lambda(actual, prediction, capacity_kw=capacity_kw)
        rows.append(
            {
                "date": str(date),
                "n_rows": int(len(generation)),
                "rmse_kw": rmse(actual, prediction),
                "accuracy_pct": accuracy,
                "interval_coverage": coverage,
                "mean_interval_width_kw": (
                    float(np.mean(generation["pred_p90"] - generation["pred_p10"]))
                    if len(generation)
                    else float("nan")
                ),
                "rating": _rating(accuracy),
            }
        )
    return rows


def _legacy_comparison(
    *,
    current: pd.DataFrame,
    legacy_path: Path,
    site: str,
    scale: str,
    capacity_kw: float,
) -> dict[str, Any]:
    if not legacy_path.is_file():
        return {
            "status": "not_comparable_legacy_prediction_missing",
            "reason": "旧预测文件不存在。",
            "legacy_path": legacy_path.as_posix(),
        }
    legacy = pd.read_parquet(legacy_path)
    required = set(_KEY_COLUMNS) | {"target", "pred_power", "is_generation_time"}
    missing = sorted(required - set(legacy.columns))
    if missing:
        return {
            "status": "not_comparable_legacy_schema_missing",
            "reason": f"旧预测缺少字段: {', '.join(missing)}",
            "legacy_path": legacy_path.as_posix(),
        }
    old = legacy.loc[:, [*_KEY_COLUMNS, "target", "pred_power", "is_generation_time"]].copy()
    old["issue_time"] = pd.to_datetime(old["issue_time"], errors="coerce")
    old["target_time"] = pd.to_datetime(old["target_time"], errors="coerce")
    old["horizon_min"] = pd.to_numeric(old["horizon_min"], errors="coerce")
    old["target"] = pd.to_numeric(old["target"], errors="coerce")
    old["pred_power"] = pd.to_numeric(old["pred_power"], errors="coerce")
    if old[_KEY_COLUMNS].isna().any().any() or old.duplicated(_KEY_COLUMNS).any():
        return {
            "status": "not_comparable_legacy_key_contract_invalid",
            "reason": "旧预测的时间键缺失或重复。",
            "legacy_path": legacy_path.as_posix(),
        }
    new = current.loc[:, [*_KEY_COLUMNS, "target", "pred_power", "is_generation_time"]].copy()
    merged = new.merge(old, on=_KEY_COLUMNS, how="inner", suffixes=("_current", "_legacy"))
    if merged.empty:
        return {
            "status": "not_comparable_no_common_prediction_keys",
            "reason": "新旧预测没有共同的发报键。",
            "legacy_path": legacy_path.as_posix(),
            "common_prediction_keys": 0,
        }

    target_difference = np.abs(
        merged["target_current"].to_numpy(dtype=np.float64)
        - merged["target_legacy"].to_numpy(dtype=np.float64)
    )
    valid_difference = target_difference[np.isfinite(target_difference)]
    target_agree = bool(len(valid_difference) == len(merged) and np.all(valid_difference <= _EPSILON))
    current_generation = merged["is_generation_time_current"].astype(bool).to_numpy()
    legacy_generation = merged["is_generation_time_legacy"].astype(bool).to_numpy()
    generation_agree = bool(np.array_equal(current_generation, legacy_generation))

    base = {
        "legacy_path": legacy_path.as_posix(),
        "common_prediction_keys": int(len(merged)),
        "common_target_start": pd.Timestamp(merged["target_time"].min()).isoformat(),
        "common_target_end": pd.Timestamp(merged["target_time"].max()).isoformat(),
        "legacy_target_max_abs_difference_kw": (
            float(np.max(valid_difference)) if len(valid_difference) else None
        ),
        "generation_flag_agree": generation_agree,
    }
    if site == "hangyan" and scale in _LEGACY_NEAR_SCALES:
        return {
            **base,
            "status": "not_comparable_feature_contract_changed",
            "reason": "杭研近端尺度的天气软标签契约已更新，旧预测不做新旧优劣比较。",
        }

    generation = merged.loc[merged["is_generation_time_current"].astype(bool)].copy()
    finite = np.isfinite(
        generation[["target_current", "pred_power_current", "pred_power_legacy"]].to_numpy(dtype=np.float64)
    ).all(axis=1)
    generation = generation.loc[finite]
    if generation.empty:
        return {
            **base,
            "status": "not_comparable_no_finite_generation_rows",
            "reason": "共同预测键没有可计算的发电时段样本。",
        }
    actual = generation["target_current"].to_numpy(dtype=np.float64)
    current_prediction = generation["pred_power_current"].to_numpy(dtype=np.float64)
    legacy_prediction = generation["pred_power_legacy"].to_numpy(dtype=np.float64)
    current_rmse = rmse(actual, current_prediction)
    legacy_rmse = rmse(actual, legacy_prediction)
    current_accuracy = east_china_lambda(actual, current_prediction, capacity_kw=capacity_kw)
    legacy_accuracy = east_china_lambda(actual, legacy_prediction, capacity_kw=capacity_kw)
    exact = target_agree and generation_agree
    return {
        **base,
        "status": "comparable_exact_shared_keys" if exact else "comparable_current_actual_rescore",
        "reason": (
            "新旧预测在共同键上的实际值和发电时段标记一致。"
            if exact
            else "旧预测按当前实际功率和发电时段标记重新评分；结果只代表共同预测键的点级比较。"
        ),
        "comparison_type": "common_prediction_key_pointwise",
        "generation_rows": int(len(generation)),
        "current": {"rmse_kw": current_rmse, "accuracy_pct": current_accuracy},
        "legacy": {"rmse_kw": legacy_rmse, "accuracy_pct": legacy_accuracy},
        "delta": {
            "rmse_kw": current_rmse - legacy_rmse,
            "accuracy_pct": current_accuracy - legacy_accuracy,
        },
    }


def _rating(accuracy: float) -> str:
    if not np.isfinite(accuracy):
        return "neutral"
    if accuracy >= 92.0:
        return "green"
    if accuracy >= 85.0:
        return "amber"
    return "red"


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _generate_site_charts(
    *,
    site: str,
    candidate_root: Path,
    records_by_scale: dict[str, pd.DataFrame],
    metrics_by_scale: dict[str, dict[str, Any]],
    common_test: dict[str, Any],
    capacity_kw: float,
    assets_dir: Path,
) -> dict[str, Any]:
    _apply_matplotlib_theme()
    assets: dict[str, Any] = {}

    common_path = assets_dir / "common_test.png"
    _plot_common_test(common_test, site=site, path=common_path)
    assets["common_test"] = _asset_reference(common_path)

    horizon_path = assets_dir / "horizon_decay.png"
    _plot_horizon_decay(metrics_by_scale, site=site, path=horizon_path)
    assets["horizon_decay"] = _asset_reference(horizon_path)

    feature_path = assets_dir / "feature_importance.png"
    _plot_feature_importance(
        site=site,
        candidate_root=candidate_root,
        path=feature_path,
    )
    assets["feature_importance"] = _asset_reference(feature_path)

    latest_by_scale: dict[str, pd.DataFrame] = {}
    for scale in SCALES:
        latest_by_scale[scale] = _latest_available(records_by_scale[scale])

    daily_cells = _generate_daily_cells(
        latest_by_scale, site=site, capacity_kw=capacity_kw, assets_dir=assets_dir,
    )
    assets["daily_cells"] = daily_cells
    if site == "hangyan":
        audit = metrics_by_scale["medium_term"].get("medium_term_coverage_audit")
        if isinstance(audit, dict):
            coverage_path = assets_dir / "medium_term_coverage.png"
            if _plot_medium_term_coverage(audit, path=coverage_path):
                assets["medium_term_coverage"] = _asset_reference(coverage_path)
    return assets


def _generate_curve_assets(
    *,
    records_by_scale: dict[str, pd.DataFrame],
    manifests_by_scale: dict[str, dict[str, Any]],
    assets_dir: Path,
) -> dict[str, dict[str, Any]]:
    """Write file://-compatible curve indexes and issue-date data shards."""
    result: dict[str, dict[str, Any]] = {}
    curve_root = assets_dir / "curves"
    for scale in SCALES:
        records = records_by_scale[scale].sort_values(
            ["issue_time", "horizon_min", "target_time"]
        ).reset_index(drop=True)
        manifest = manifests_by_scale[scale]
        try:
            expected_point_count = int(manifest.get("prediction_length") or 0)
        except (TypeError, ValueError):
            expected_point_count = 0

        scale_dir = curve_root / scale
        scale_dir.mkdir(parents=True, exist_ok=True)
        shards: dict[str, dict[str, Any]] = {}
        entries: list[dict[str, Any]] = []
        selection_entries: list[tuple[dict[str, Any], pd.Timestamp]] = []

        for issue_time, group in records.groupby("issue_time", sort=True):
            curve = group.sort_values(["horizon_min", "target_time"]).reset_index(drop=True)
            issue_timestamp = pd.Timestamp(issue_time)
            issue_key = issue_timestamp.isoformat()
            issue_date = issue_timestamp.strftime("%Y-%m-%d")
            points = [
                [
                    pd.Timestamp(row.target_time).isoformat(),
                    int(row.horizon_min),
                    float(row.target),
                    float(row.pred_power),
                    float(row.pred_p10),
                    float(row.pred_p90),
                    bool(row.is_generation_time),
                ]
                for row in curve.itertuples(index=False)
            ]
            point_count = len(points)
            unique_horizons = int(curve["horizon_min"].nunique())
            complete = bool(
                expected_point_count
                and point_count == expected_point_count
                and unique_horizons == expected_point_count
            )
            entry = {
                "issue_time": issue_key,
                "point_count": point_count,
                "is_complete": complete,
                "has_generation_time": bool(curve["is_generation_time"].any()),
            }
            entries.append(entry)
            selection_entries.append((entry, pd.Timestamp(curve["target_time"].median())))
            shards.setdefault(issue_date, {"scale": scale, "issue_date": issue_date, "issues": {}})[
                "issues"
            ][issue_key] = points

        default_entry = _select_default_curve_entry(
            selection_entries,
            test_midpoint=records["target_time"].min()
            + (records["target_time"].max() - records["target_time"].min()) / 2,
        )
        for issue_date, payload in shards.items():
            part_path = scale_dir / f"{issue_date}.js"
            scale_literal = json.dumps(scale, ensure_ascii=False)
            date_literal = json.dumps(issue_date, ensure_ascii=False)
            _write_text(
                part_path,
                "window.TIANYANYUN_CURVE_PARTS = window.TIANYANYUN_CURVE_PARTS || {};\n"
                f"window.TIANYANYUN_CURVE_PARTS[{scale_literal}] = "
                f"window.TIANYANYUN_CURVE_PARTS[{scale_literal}] || {{}};\n"
                f"window.TIANYANYUN_CURVE_PARTS[{scale_literal}][{date_literal}] = "
                f"{_compact_json(payload)};\n",
            )

        index_payload = {
            "scale": scale,
            "expected_point_count": expected_point_count or None,
            "default_issue_time": default_entry["issue_time"],
            "entry_format": [
                "issue_time",
                "point_count",
                "is_complete",
                "has_generation_time",
            ],
            "entries": [
                [
                    entry["issue_time"],
                    entry["point_count"],
                    entry["is_complete"],
                    entry["has_generation_time"],
                ]
                for entry in entries
            ],
        }
        index_path = scale_dir / "index.js"
        scale_literal = json.dumps(scale, ensure_ascii=False)
        _write_text(
            index_path,
            "window.TIANYANYUN_CURVE_INDEX = window.TIANYANYUN_CURVE_INDEX || {};\n"
            f"window.TIANYANYUN_CURVE_INDEX[{scale_literal}] = {_compact_json(index_payload)};\n",
        )
        result[scale] = {
            "index": f"assets/curves/{scale}/index.js",
            "issue_count": len(entries),
            "point_count": int(len(records)),
            "part_count": len(shards),
            "default_issue_time": default_entry["issue_time"],
        }
    return result


def _select_default_curve_entry(
    entries: list[tuple[dict[str, Any], pd.Timestamp]],
    *,
    test_midpoint: pd.Timestamp,
) -> dict[str, Any]:
    if not entries:
        raise ValueError("Cannot select a default curve from no prediction records")
    complete_generation = [
        item for item in entries if item[0]["is_complete"] and item[0]["has_generation_time"]
    ]
    if complete_generation:
        candidates = complete_generation
    else:
        generation = [item for item in entries if item[0]["has_generation_time"]]
        pool = generation or entries
        longest = max(int(item[0]["point_count"]) for item in pool)
        candidates = [item for item in pool if int(item[0]["point_count"]) == longest]
    return min(
        candidates,
        key=lambda item: abs((item[1] - test_midpoint).total_seconds()),
    )[0]


def _asset_reference(path: Path) -> str:
    return f"assets/{path.name}"


def _apply_matplotlib_theme() -> None:
    plt.rcParams.update(
        {
            "font.family": ["PingFang SC", "Hiragino Sans GB", "Arial Unicode MS", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "axes.titleweight": "bold",
            "axes.labelcolor": _INK,
            "xtick.color": _MUTED,
            "ytick.color": _MUTED,
            "text.color": _INK,
            "axes.edgecolor": "#b9d8ec",
            "axes.linewidth": 0.7,
            "grid.color": "#d7e7f1",
            "grid.linewidth": 0.6,
        }
    )


def _plot_common_test(common_test: dict[str, Any], *, site: str, path: Path) -> None:
    metrics = common_test.get("metrics")
    if not isinstance(metrics, list):
        raise ValueError(f"Common-test report input is missing metrics for {site}")
    by_scale = {item.get("scale"): item for item in metrics if isinstance(item, dict)}
    labels = [SCALE_LABELS[scale] for scale in SCALES]
    accuracy = [float(by_scale.get(scale, {}).get("accuracy_pct", np.nan)) for scale in SCALES]
    rmse_values = [float(by_scale.get(scale, {}).get("rmse_kw", np.nan)) for scale in SCALES]
    colors = [_rating_color(value) for value in accuracy]

    figure, axes = plt.subplots(1, 2, figsize=(13.8, 4.5), dpi=170)
    figure.patch.set_facecolor("#ffffff")
    x = np.arange(len(SCALES))

    axes[0].axhspan(92, 100, color="#dcfce7", zorder=0)
    axes[0].axhspan(85, 92, color="#fef3c7", zorder=0)
    axes[0].axhspan(0, 85, color="#fee2e2", zorder=0)
    bars = axes[0].bar(x, accuracy, color=colors, width=0.62, zorder=2)
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel("发电准确率 (%)")
    axes[0].set_xticks(x, labels)
    axes[0].set_title("共同测试集 · 最近可用预测")
    axes[0].grid(axis="y", zorder=1)
    for bar, value in zip(bars, accuracy):
        if np.isfinite(value):
            axes[0].text(
                bar.get_x() + bar.get_width() / 2,
                min(value + 2.4, 98.5),
                f"{value:.2f}%",
                ha="center",
                va="bottom",
                fontsize=8.5,
                color=_INK,
            )

    rmse_bars = axes[1].bar(x, rmse_values, color="#0c4a6e", width=0.62)
    axes[1].set_ylabel("RMSE (kW)")
    axes[1].set_xticks(x, labels)
    axes[1].set_title("共同测试集 · 发电时段误差")
    axes[1].grid(axis="y")
    for bar, value in zip(rmse_bars, rmse_values):
        if np.isfinite(value):
            axes[1].text(
                bar.get_x() + bar.get_width() / 2,
                value + max(max(rmse_values) * 0.025, 0.15),
                f"{value:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                color=_INK,
            )
    common_rows = int(common_test.get("common_target_times") or 0)
    generation_rows = int(common_test.get("generation_target_times") or 0)
    figure.suptitle(
        f"{SITE_LABELS[site]} · 五尺度严格共同目标时刻交集"
        f"  |  {common_rows:,} 个目标点，{generation_rows:,} 个发电时段点",
        x=0.02,
        ha="left",
        fontsize=12,
        fontweight="bold",
    )
    figure.text(
        0.02,
        0.02,
        "准确率颜色：绿色 >= 92%，琥珀色 >= 85%，红色 < 85%。共同测试集用于横向尺度比较，不替代各尺度华东规则。",
        fontsize=8.5,
        color=_MUTED,
    )
    figure.tight_layout(rect=(0, 0.07, 1, 0.91))
    figure.savefig(path, bbox_inches="tight", facecolor=figure.get_facecolor())
    plt.close(figure)


def _plot_horizon_decay(
    metrics_by_scale: dict[str, dict[str, Any]],
    *,
    site: str,
    path: Path,
) -> None:
    figure, axes = plt.subplots(2, 3, figsize=(14, 8.3), dpi=170)
    figure.patch.set_facecolor("#ffffff")
    for axis, scale in zip(axes.flat, SCALES):
        curve = metrics_by_scale[scale].get("horizon_curve")
        frame = pd.DataFrame(curve if isinstance(curve, list) else [])
        if frame.empty:
            axis.text(0.5, 0.5, "无可用时域数据", ha="center", va="center", color=_MUTED)
            axis.set_axis_off()
            continue
        horizons = pd.to_numeric(frame.get("horizon_min"), errors="coerce") / 60.0
        accuracy = pd.to_numeric(frame.get("accuracy_pct"), errors="coerce")
        rows = pd.to_numeric(frame.get("n_rows"), errors="coerce")
        valid = np.isfinite(horizons) & np.isfinite(accuracy) & (rows > 0)
        if valid.any():
            n_valid = int(valid.sum())
            lw = 1.0 if n_valid <= 32 else 0.6
            ms = 3.0 if n_valid <= 32 else 1.8
            axis.plot(
                horizons.loc[valid],
                accuracy.loc[valid],
                color=_PREDICTION,
                linewidth=lw,
                marker="o",
                markersize=ms,
                zorder=2,
            )
            lower = max(0.0, min(80.0, float(accuracy.loc[valid].min()) - 4.0))
            axis.set_ylim(lower, 100)
        axis.set_title(f"{SCALE_LABELS[scale]} · {SCALE_WINDOWS[scale]}", loc="left", fontsize=10)
        axis.set_xlabel("预测时域 (小时)")
        axis.set_ylabel("发电准确率 (%)")
        axis.grid(axis="both", zorder=1)
    axes.flat[-1].axis("off")
    figure.suptitle(
        f"{SITE_LABELS[site]} · 多尺度逐时域准确率变化",
        x=0.02,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )
    figure.text(
        0.02,
        0.015,
        "每个点直接来自训练后 prediction_records 的发电时段统计；零样本时域不连接、不插值。",
        fontsize=8.5,
        color=_MUTED,
    )
    figure.tight_layout(rect=(0, 0.06, 1, 0.93))
    figure.savefig(path, bbox_inches="tight", facecolor=figure.get_facecolor())
    plt.close(figure)


def _plot_feature_importance(
    *,
    site: str,
    candidate_root: Path,
    path: Path,
) -> None:
    """Show top gain features from the package-relative CSVs when present."""
    figure, axes = plt.subplots(2, 3, figsize=(14, 8.3), dpi=170)
    figure.patch.set_facecolor("#ffffff")
    for axis, scale in zip(axes.flat, SCALES):
        importance_path = candidate_root / scale / site / "artifacts" / "feature_importance.csv"
        if not importance_path.is_file():
            axis.text(0.5, 0.5, "无特征重要性产物", ha="center", va="center", color=_MUTED)
            axis.set_axis_off()
            continue
        frame = pd.read_csv(importance_path)
        required = {"feature", "importance_gain"}
        if required - set(frame.columns):
            axis.text(0.5, 0.5, "特征重要性字段不完整", ha="center", va="center", color=_MUTED)
            axis.set_axis_off()
            continue
        grouped = (
            frame.assign(importance_gain=pd.to_numeric(frame["importance_gain"], errors="coerce"))
            .groupby("feature", as_index=False)["importance_gain"]
            .sum()
            .dropna()
            .sort_values("importance_gain", ascending=True)
            .tail(8)
        )
        total = float(grouped["importance_gain"].sum())
        values = grouped["importance_gain"].to_numpy(dtype=np.float64)
        labels = grouped["feature"].astype(str).tolist()
        axis.barh(labels, values, color="#0c4a6e")
        axis.set_title(f"{SCALE_LABELS[scale]} · Top 8", loc="left", fontsize=10)
        axis.tick_params(axis="y", labelsize=7.5)
        axis.tick_params(axis="x", labelsize=7.5)
        axis.grid(axis="x")
        if total > 0:
            axis.set_xlabel("Gain", fontsize=8)
    axes.flat[-1].axis("off")
    figure.suptitle(
        f"{SITE_LABELS[site]} · 当前模型特征重要性",
        x=0.02,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )
    figure.text(
        0.02,
        0.015,
        "单点尺度已将各 horizon 预测头的 gain 合并；数值只用于模型解释，不表示因果贡献。",
        fontsize=8.5,
        color=_MUTED,
    )
    figure.tight_layout(rect=(0, 0.06, 1, 0.93))
    figure.savefig(path, bbox_inches="tight", facecolor=figure.get_facecolor())
    plt.close(figure)


def _plot_daily_cell(
    selected: pd.DataFrame,
    *,
    day: str,
    scale: str,
    capacity_kw: float,
    path: Path,
) -> float:
    """Render a single day × single scale chart. Returns accuracy for the day."""
    group = selected.loc[selected["target_time"].dt.strftime("%Y-%m-%d") == day].copy()
    group = group.sort_values("target_time")
    generation = group.loc[group["is_generation_time"]]
    actual = generation["target"].to_numpy(dtype=np.float64)
    prediction = generation["pred_power"].to_numpy(dtype=np.float64)
    accuracy = east_china_lambda(actual, prediction, capacity_kw=capacity_kw)

    figure, axis = plt.subplots(1, 1, figsize=(3.5, 2.5), dpi=180)
    figure.patch.set_facecolor("#ffffff")
    axis.set_facecolor("#ffffff")
    if not group.empty:
        hours = group["target_time"].dt.hour.to_numpy() + group["target_time"].dt.minute.to_numpy() / 60.0
        lower = group["pred_p10"].to_numpy(dtype=np.float64)
        upper = group["pred_p90"].to_numpy(dtype=np.float64)
        axis.fill_between(hours, lower, upper, color=_P10_P90, alpha=0.35, linewidth=0, zorder=1)
        if scale == "single_point" and len(hours) > 200:
            step = max(1, len(hours) // 120)
            s = slice(None, None, step)
            axis.plot(hours[s], group["target"].to_numpy()[s], color=_ACTUAL, linewidth=0.3, marker=".", markersize=2.5, zorder=3)
            axis.plot(hours[s], group["pred_power"].to_numpy()[s], color=_PREDICTION, linewidth=0.3, marker=".", markersize=2.5, zorder=4)
        else:
            axis.plot(hours, group["target"], color=_ACTUAL, linewidth=0.5, marker=".", markersize=3.0, zorder=3)
            axis.plot(hours, group["pred_power"], color=_PREDICTION, linewidth=0.5, marker=".", markersize=3.0, zorder=4)
    axis.set_xlim(0, 24)
    axis.set_ylim(0, capacity_kw * 1.06)
    axis.set_xticks(range(0, 25, 2))
    axis.set_xticklabels([f"{h:02d}" for h in range(0, 25, 2)])
    axis.tick_params(axis="both", labelsize=7)
    axis.grid(axis="both", alpha=0.5, linewidth=0.4, zorder=0)
    axis.set_ylabel("kW", fontsize=8)
    axis.set_xlabel("时刻", fontsize=8)
    label = "N/A" if not np.isfinite(accuracy) else f"{accuracy:.1f}%"
    axis.set_title(f"{day[5:]}  {label}", fontsize=9, color=_rating_color(accuracy), fontweight="bold")
    figure.tight_layout()
    figure.savefig(path, bbox_inches="tight", facecolor=figure.get_facecolor())
    plt.close(figure)
    return accuracy


def _generate_daily_cells(
    latest_by_scale: dict[str, pd.DataFrame],
    *,
    site: str,
    capacity_kw: float,
    assets_dir: Path,
) -> dict[str, list[str]]:
    """Generate per-day per-scale chart images. Returns {scale: [asset_path, ...]}."""
    result: dict[str, list[str]] = {}
    for scale in SCALES:
        selected = latest_by_scale[scale]
        dates = sorted(selected["target_time"].dt.strftime("%Y-%m-%d").drop_duplicates())
        paths: list[str] = []
        for day in dates:
            chart_path = assets_dir / f"daily_{scale}_{day}.png"
            _plot_daily_cell(selected, day=day, scale=scale, capacity_kw=capacity_kw, path=chart_path)
            paths.append(_asset_reference(chart_path))
        result[scale] = paths
    return result


def _plot_medium_term_coverage(audit: dict[str, Any], *, path: Path) -> bool:
    daily = audit.get("daily")
    if not isinstance(daily, list) or not daily:
        return False
    frame = pd.DataFrame(daily)
    frame["complete_batches"] = pd.to_numeric(frame.get("complete_batches"), errors="coerce")
    frame["date"] = frame.get("date", "").astype(str)
    colors = ["#15803d" if value == 20 else "#b91c1c" for value in frame["complete_batches"]]
    figure, axis = plt.subplots(figsize=(13.8, 4.1), dpi=180)
    figure.patch.set_facecolor("#ffffff")
    axis.bar(np.arange(len(frame)), frame["complete_batches"], color=colors, width=0.74)
    axis.axhline(20, color=_TEAL, linewidth=1.1, linestyle="--")
    axis.set_ylim(0, 22)
    axis.set_yticks((0, 5, 10, 15, 20))
    axis.set_ylabel("完整发报曲线数 / 20")
    axis.set_xticks(np.arange(len(frame)), [value[5:] for value in frame["date"]], rotation=45, ha="right")
    axis.grid(axis="y")
    axis.set_title("杭研站 · 中期严格华东窗口覆盖", loc="left", fontsize=12, fontweight="bold")
    complete_days = _format_int(audit.get("complete_target_day_count"))
    expected_days = _format_int(audit.get("expected_target_day_count"))
    complete_batches = _format_int(audit.get("complete_batch_count"))
    expected_batches = _format_int(audit.get("expected_batch_count"))
    figure.text(
        0.01,
        0.015,
        "仅 20/20 的日期可纳入严格中期华东结果。"
        f"本轮为 {complete_days}/{expected_days} 个完整目标日、"
        f"{complete_batches}/{expected_batches} 条曲线，因此正式结果为 N/A。",
        fontsize=8.5,
        color=_MUTED,
    )
    figure.tight_layout(rect=(0, 0.07, 1, 1))
    figure.savefig(path, bbox_inches="tight", facecolor=figure.get_facecolor())
    plt.close(figure)
    return True


def _chunked(values: list[str], *, size: int) -> Iterable[list[str]]:
    for index in range(0, len(values), size):
        yield values[index : index + size]


def _rating_color(accuracy: float) -> str:
    return {"green": _GREEN, "amber": _AMBER, "red": _RED, "neutral": _MUTED}[_rating(accuracy)]


def _render_report_html(
    *,
    report_data: dict[str, Any],
    report_data_filename: str,
    report_data_script_filename: str,
) -> str:
    site = str(report_data["site"])
    site_label = str(report_data["site_label"])
    test_window = report_data["test_window"]
    scale_summaries = report_data["scale_summaries"]
    assets = report_data["assets"]
    common_test = report_data["common_test"]
    report_context = report_data["report_context"]
    release_qualification = report_data["release_qualification"]
    common_selection = _common_test_selection_label(common_test)
    comparisons = report_data["comparisons"]
    daily_latest = report_data["daily_latest"]
    common_metrics_by_scale = _common_metrics_by_scale(common_test)
    overview_rows = "".join(
        _overview_row(scale_summaries[scale], common_metrics_by_scale.get(scale))
        for scale in SCALES
    )
    common_rows = "".join(_common_test_row(item) for item in common_test.get("metrics", []))
    comparison_rows = "".join(
        _comparison_row(scale, comparisons.get(scale, {})) for scale in SCALES
    )
    kpi_cards = "".join(
        _kpi_card(scale_summaries[scale], common_metrics_by_scale.get(scale))
        for scale in SCALES
    )
    tab_buttons = _tab_button("overview", "总览矩阵", selected=True) + "\n" + "\n".join(
        _tab_button(scale, SCALE_LABELS[scale], selected=False) for scale in SCALES
    )
    scale_panels = "\n".join(
        _scale_detail_section(
            site=site,
            scale=scale,
            summary=scale_summaries[scale],
            daily_rows=daily_latest.get(scale, []),
            matrices=assets.get("daily_cells", {}).get(scale, []),
            curve_asset=assets["curves"].get(scale, {}),
            comparison=comparisons.get(scale, {}),
            common_metric=common_metrics_by_scale.get(scale),
            assets=assets,
        )
        for scale in SCALES
    )
    source_rows = "".join(
        f"<li><code>{_html(path)}</code></li>" for path in _source_paths(report_data)
    )
    generated_at = _format_datetime(report_data.get("generated_at_utc"))
    report_run = _html(str(report_data["run_id"]))
    capacity = _format_number(report_data.get("capacity_kw"), digits=1)
    common_points = _format_int(common_test.get("common_target_times"))
    generation_points = _format_int(common_test.get("generation_target_times"))
    timezone_name = _html(str(report_data.get("site_timezone") or "站点本地时间"))
    weather_source_note = _html(_WEATHER_SOURCE_NOTE)

    overview_daily_grid = _overview_daily_grid(assets.get("daily_cells", {}))

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="color-scheme" content="light">
  <title>天眼云 | {site_label} 多尺度预测报告</title>
  <link rel="stylesheet" href="{_html(str(assets['stylesheet']))}">
</head>
<body>
  <header class="banner">
    <div class="banner-content">
      <div class="banner-copy">
        <p class="banner-kicker">Cloud Eye / Forecast Operations</p>
        <h1>天眼云 <span>Cloud Eye</span></h1>
        <p class="banner-lead">{_html(site_label)} · {capacity} kW · LightGBM</p>
        <p class="banner-lead">多尺度光伏功率预测 · 5 尺度 × {_html(str(test_window['days']))} 天测试集</p>
      </div>
      <aside class="banner-side" aria-label="测试集参数">
        <span class="banner-side-title">测试集参数</span>
        <div class="banner-param"><span class="banner-param-label">测试集</span><span class="banner-param-value">{ _html(str(test_window['start'])) } — { _html(str(test_window['end'])) }</span></div>
        <div class="banner-param"><span class="banner-param-label">测试天数</span><span class="banner-param-value">{_html(str(test_window['days']))} 天</span></div>
        <div class="banner-param"><span class="banner-param-label">装机容量</span><span class="banner-param-value">{capacity} kW</span></div>
        <div class="banner-param"><span class="banner-param-label">模型</span><span class="banner-param-value">5 尺度 × LightGBM</span></div>
        <div class="banner-param"><span class="banner-param-label">站点时间</span><span class="banner-param-value">{timezone_name}</span></div>
      </aside>
    </div>
  </header>

  <nav class="kpi-bar" aria-label="五尺度测试集主指标">
    <div class="kpi-inner">{kpi_cards}</div>
  </nav>
  <nav class="tab-nav" aria-label="报告视图">
    <div class="tab-nav-inner" role="tablist" aria-label="报告尺度">{tab_buttons}</div>
  </nav>

  <main class="report-main">
    <section id="tab-overview" class="tab-panel" role="tabpanel" aria-labelledby="tab-control-overview">
      <section class="content-section">
        <h2>五尺度测试集总览</h2>
        <p class="section-intro">五尺度使用同一组测试集目标时刻进行横向比较。</p>
        <div class="summary-band">
          <div class="summary-cell"><span class="summary-label">测试目标日</span><strong class="summary-value">{_html(str(test_window['days']))} 日</strong></div>
          <div class="summary-cell"><span class="summary-label">共同目标点</span><strong class="summary-value">{common_points}</strong></div>
          <div class="summary-cell"><span class="summary-label">共同发电样本</span><strong class="summary-value">{generation_points}</strong></div>
        </div>
        <div class="table-wrap">
          <table>
            <thead><tr><th>尺度</th><th>预测时域</th><th class="number">发电样本</th><th class="number">RMSE (kW)</th><th class="number">准确率</th><th class="number">P10-P90 覆盖率</th></tr></thead>
            <tbody>{overview_rows}</tbody>
          </table>
        </div>
        <p class="section-intro" style="margin-top:18px">下表与顶部 KPI 使用同一统计口径。</p>
        <figure class="figure"><a href="{_html(str(assets['common_test']))}" data-lightbox><img src="{_html(str(assets['common_test']))}" alt="五尺度测试集性能对比"></a><figcaption>点击图表可放大查看。</figcaption></figure>
        <div class="table-wrap" style="margin-top:18px"><table><thead><tr><th>尺度</th><th class="number">发电样本</th><th class="number">RMSE (kW)</th><th class="number">准确率</th><th class="number">P10-P90 覆盖率</th><th class="number">平均区间宽度 (kW)</th></tr></thead><tbody>{common_rows}</tbody></table></div>
      </section>

      <section class="content-section">
        <h2>五尺度逐日功率对比</h2>
        <p class="section-intro">每个尺度按天展示预测与实际功率。黑点 = 实际，红点 = 预测，浅蓝带 = P10–P90。点击单图可放大查看。</p>
        {overview_daily_grid}
      </section>

      <section class="content-section">
        <h2>各尺度时域准确率</h2>
        <p class="section-intro">每个点由预测记录中相同 horizon 的发电时段统计得到，不平滑、不补点。</p>
        <figure class="figure"><a href="{_html(str(assets['horizon_decay']))}" data-lightbox><img src="{_html(str(assets['horizon_decay']))}" alt="各尺度时域准确率"></a></figure>
        <figure class="figure"><a href="{_html(str(assets['feature_importance']))}" data-lightbox><img src="{_html(str(assets['feature_importance']))}" alt="特征重要性"></a><figcaption>特征 gain 用于模型解释，不表达因果关系。</figcaption></figure>
      </section>

      <section class="content-section">
        <h2>新旧模型对比</h2>
        <p class="section-intro">新旧模型在共同预测键上的逐尺度比较。</p>
        <div class="table-wrap"><table><thead><tr><th>尺度</th><th>可比性</th><th class="number">共同键</th><th class="number">发电样本</th><th class="number">旧准确率</th><th class="number">新准确率</th><th class="number">准确率差值</th><th class="number">RMSE 差值</th></tr></thead><tbody>{comparison_rows}</tbody></table></div>
      </section>

      <section class="content-section">
        <h2>数据溯源</h2>
        <div class="callout"><strong>天气数据：</strong>{weather_source_note}</div>
        <details><summary>报告数据文件</summary><ul><li><code>{_html(report_data_filename)}</code></li></ul></details>
        <details><summary>背景图来源</summary><ul><li><a href="{_html(str(assets['bg_attribution']))}" target="_blank">来源与许可</a></li></ul></details>
      </section>
    </section>
    {scale_panels}
  </main>

  <dialog id="image-dialog" class="image-dialog"><div class="image-dialog-inner"><button class="icon-button dialog-close" type="button" title="关闭图表" aria-label="关闭图表">×</button><img src="" alt=""></div></dialog>
  <footer class="footer"><div class="footer-inner">天眼云 Cloud Eye · 多尺度光伏功率预测报告</div></footer>
  <script src="{_html(report_data_script_filename)}"></script>
  <script src="{_html(str(assets['script']))}" defer></script>
</body>
</html>
"""


def _overview_daily_grid(daily_cells: dict[str, list[str]]) -> str:
    parts: list[str] = []
    for scale in SCALES:
        cells = daily_cells.get(scale, [])
        figures = "".join(
            f'<figure class="figure"><a href="{_html(path)}" data-lightbox><img src="{_html(path)}" alt="{_html(SCALE_LABELS[scale])}"></a></figure>'
            for path in cells
        )
        parts.append(
            f'<div class="scale-row"><h3>{_html(SCALE_LABELS[scale])}</h3>'
            f'<div class="daily-grid">{figures}</div></div>'
        )
    return "\n".join(parts)


def _common_metrics_by_scale(common_test: dict[str, Any]) -> dict[str, dict[str, Any]]:
    metrics = common_test.get("metrics")
    if not isinstance(metrics, list):
        return {}
    values: dict[str, dict[str, Any]] = {}
    for item in metrics:
        if not isinstance(item, dict):
            continue
        scale = item.get("scale")
        if isinstance(scale, str) and scale in SCALES:
            values[scale] = item
    return values


def _common_test_selection_label(common_test: dict[str, Any]) -> str:
    selection = str(common_test.get("selection") or "")
    if selection == "latest_issue_per_target_time":
        return "每个目标时刻取最近一次可用发报"
    if selection:
        return f"记录选择规则：{selection}"
    return "选择规则未标注"


def _overview_row(summary: dict[str, Any], common_metric: dict[str, Any] | None) -> str:
    common = common_metric or {}
    return (
        "<tr>"
        f"<td><strong>{_html(str(summary.get('label', '')))}</strong></td>"
        f"<td>{_html(str(summary.get('window', '')))}</td>"
        f"<td class=\"number\">{_format_int(common.get('n_rows'))}</td>"
        f"<td class=\"number\">{_format_number(common.get('rmse_kw'))}</td>"
        f"<td class=\"number\">{_format_percent(common.get('accuracy_pct'))}</td>"
        f"<td class=\"number\">{_format_percent(common.get('interval_coverage'), digits=1)}</td>"
        "</tr>"
    )


def _common_test_row(item: Any) -> str:
    if not isinstance(item, dict):
        return ""
    scale = str(item.get("scale") or "")
    return (
        "<tr>"
        f"<td><strong>{_html(SCALE_LABELS.get(scale, scale))}</strong></td>"
        f"<td class=\"number\">{_format_int(item.get('n_rows'))}</td>"
        f"<td class=\"number\">{_format_number(item.get('rmse_kw'))}</td>"
        f"<td class=\"number\">{_format_percent(item.get('accuracy_pct'))}</td>"
        f"<td class=\"number\">{_format_percent(item.get('interval_coverage'), digits=1)}</td>"
        f"<td class=\"number\">{_format_number(item.get('mean_interval_width_kw'))}</td>"
        "</tr>"
    )


ARCHITECTURE_LABELS = {
    "per_horizon": "逐时域独立模型",
    "single_model": "统一模型",
    "multi_horizon_unified": "多时域联合模型",
}


def _tab_button(key: str, label: str, *, selected: bool) -> str:
    return (
        f'<button id="tab-control-{_html(key)}" class="tab-button" type="button" '
        f'role="tab" aria-controls="tab-{_html(key)}" '
        f'aria-selected="{str(selected).lower()}" tabindex="{0 if selected else -1}">'
        f"{_html(label)}</button>"
    )


def _kpi_card(
    summary: dict[str, Any],
    common_metric: dict[str, Any] | None,
) -> str:
    scale = str(summary.get("scale") or "")
    common = common_metric or {}
    value = _format_percent(common.get("accuracy_pct"))
    sample_count = _format_int(common.get("n_rows"))
    return (
        f'<button class="kpi-card" type="button" data-open-tab="{_html(scale)}" '
        f'aria-label="打开{_html(SCALE_LABELS.get(scale, scale))}报告">'
        f'<span class="kpi-name">{_html(SCALE_LABELS.get(scale, scale))}</span>'
        f'<strong class="kpi-value">{_html(value)}</strong>'
        f'<span class="kpi-sub">RMSE {_format_number(common.get("rmse_kw"))} kW · {sample_count} 个发电样本</span>'
        "</button>"
    )


def _curve_browser_section(*, scale: str, curve_asset: dict[str, Any]) -> str:
    issue_count = _format_int(curve_asset.get("issue_count"))
    point_count = _format_int(curve_asset.get("point_count"))
    part_count = _format_int(curve_asset.get("part_count"))
    return f"""
        <div class="curve-browser" data-curve-browser data-scale="{_html(scale)}">
          <div class="curve-toolbar">
            <label class="field-label">发报日期<select data-curve-date aria-label="选择发报日期"></select></label>
            <label class="field-label">发报时间<input type="time" step="60" data-curve-issue-time aria-label="选择发报时间"></label>
            <label class="field-label">发报位置<input type="range" min="0" value="0" data-curve-position aria-label="调整发报位置"></label>
            <div class="curve-actions" aria-label="曲线导航">
              <button class="icon-button" type="button" data-curve-prev title="上一条发报" aria-label="上一条发报">&lsaquo;</button>
              <button class="icon-button" type="button" data-curve-next title="下一条发报" aria-label="下一条发报">&rsaquo;</button>
              <button class="icon-button" type="button" data-curve-scroll-left title="向左查看完整曲线" aria-label="向左查看完整曲线">&larr;</button>
              <button class="icon-button" type="button" data-curve-scroll-right title="向右查看完整曲线" aria-label="向右查看完整曲线">&rarr;</button>
            </div>
          </div>
          <div class="curve-meta">
            <span>发报 <strong data-curve-issue>等待选择</strong></span>
            <span>目标范围 <strong data-curve-range>等待选择</strong></span>
            <span>曲线点数 <strong data-curve-count>等待选择</strong></span>
            <span>完整性 <strong data-curve-completeness>等待选择</strong></span>
            <span>曲线内准确率 <strong data-curve-accuracy>等待选择</strong></span>
            <span data-curve-samples></span>
          </div>
          <div class="curve-legend" aria-label="曲线图例">
            <span class="legend-item"><span class="legend-line legend-actual"></span>实际功率</span>
            <span class="legend-item"><span class="legend-line legend-prediction"></span>点预测</span>
            <span class="legend-item"><span class="legend-band"></span>P10-P90</span>
          </div>
          <div class="curve-viewport"><canvas class="curve-canvas" aria-label="完整发报曲线" role="img"></canvas></div>
          <div class="curve-footer"><span class="curve-readout" data-curve-readout>移动光标可读取单点值。</span><span>{issue_count} 条发报 · {point_count} 个预测点 · {part_count} 个本地数据分片</span></div>
          <div class="curve-status" data-curve-status></div>
        </div>
    """


def _horizon_table(summary: dict[str, Any]) -> str:
    curve = summary.get("horizon_curve") or []
    rows: list[str] = []
    for item in curve:
        if not isinstance(item, dict):
            continue
        n_rows = _number_or_none(item.get("n_rows"))
        row_status = "with_samples" if n_rows is not None and n_rows > 0 else "no_samples"
        rows.append(
            "<tr "
            f'data-sample-status="{row_status}" '
            f'data-horizon="{_data_number(item.get("horizon_min"))}" '
            f'data-rows="{_data_number(item.get("n_rows"))}" '
            f'data-rmse="{_data_number(item.get("rmse_kw"))}" '
            f'data-accuracy="{_data_number(item.get("accuracy_pct"))}" '
            f'data-coverage="{_data_number(item.get("interval_coverage"))}">'
            f"<td class=\"number\">{_format_number(item.get('horizon_min'), digits=0)}</td>"
            f"<td class=\"number\">{_format_int(item.get('n_rows'))}</td>"
            f"<td class=\"number\">{_format_number(item.get('rmse_kw'))}</td>"
            f"<td class=\"number\">{_format_percent(item.get('accuracy_pct'))}</td>"
            f"<td class=\"number\">{_format_percent(item.get('interval_coverage'), digits=1)}</td>"
            f"<td class=\"number\">{_format_number(item.get('mean_interval_width_kw'))}</td>"
            "</tr>"
        )
    body = "".join(rows) or "<tr><td colspan=\"6\">无可用时域数据。</td></tr>"
    return f"""
        <div class="horizon-tools">
          <label class="field-label">样本筛选
            <select data-horizon-filter aria-label="筛选逐时域样本">
              <option value="all">全部时域</option>
              <option value="with_samples">仅有发电样本</option>
              <option value="no_samples">仅零样本</option>
            </select>
          </label>
          <span class="muted">点击表头可排序。</span>
        </div>
        <div class="horizon-table-wrap">
          <table>
            <thead><tr>
              <th class="number"><button class="sort-button" type="button" data-sort-key="horizon">时域 (min)</button></th>
              <th class="number"><button class="sort-button" type="button" data-sort-key="rows">发电样本</button></th>
              <th class="number"><button class="sort-button" type="button" data-sort-key="rmse">RMSE (kW)</button></th>
              <th class="number"><button class="sort-button" type="button" data-sort-key="accuracy">发电准确率</button></th>
              <th class="number"><button class="sort-button" type="button" data-sort-key="coverage">P10-P90 覆盖率</button></th>
              <th class="number">平均区间宽度 (kW)</th>
            </tr></thead>
            <tbody>{body}</tbody>
          </table>
        </div>
    """


def _data_number(value: Any) -> str:
    number = _number_or_none(value)
    return "nan" if number is None else f"{number:.12g}"


def _scale_detail_section(
    *,
    site: str,
    scale: str,
    summary: dict[str, Any],
    daily_rows: list[dict[str, Any]],
    matrices: list[str],
    curve_asset: dict[str, Any],
    comparison: dict[str, Any],
    common_metric: dict[str, Any] | None,
    assets: dict[str, Any],
) -> str:
    raw = summary.get("raw_generation_time") or {}
    regional = summary.get("east_china") or {}
    regional_summary = regional.get("summary") or {}
    daily_accuracy = [
        _number_or_none(row.get("accuracy_pct")) for row in daily_rows if isinstance(row, dict)
    ]
    finite_accuracy = [value for value in daily_accuracy if value is not None]
    daily_range = (
        "N/A"
        if not finite_accuracy
        else f"{min(finite_accuracy):.2f}% — {max(finite_accuracy):.2f}%"
    )
    daily_cells = assets.get("daily_cells", {}).get(scale, [])
    daily_figures = "".join(
        f'<figure class="figure"><a href="{_html(path)}" data-lightbox><img src="{_html(path)}" alt="{_html(SCALE_LABELS[scale])}"></a></figure>'
        for path in daily_cells
    )
    raw_accuracy = _number_or_none(raw.get("accuracy_pct"))
    regional_accuracy = _number_or_none(regional_summary.get("accuracy_pct"))
    east_display = _east_china_display(regional.get("status"), regional_accuracy, raw_accuracy)
    east_label, east_note = _east_china_metric_context(regional.get("status"))
    parity = summary.get("parity") or {}
    temporal = summary.get("temporal_availability") or {}
    parity_status = str(parity.get("status") or "not_recorded")
    comparison_status = str(comparison.get("status") or "not_recorded")
    comparison_reason = str(comparison.get("reason") or "").strip()
    medium_limit = (
        _medium_term_limit_section(site, summary, assets) if scale == "medium_term" else ""
    )
    return f"""
    <section id="tab-{_html(scale)}" class="tab-panel" role="tabpanel" aria-labelledby="tab-control-{_html(scale)}" hidden>
      <section class="content-section">
        <h2>逐日功率对比</h2>
        <p class="section-intro">{_html(SCALE_LABELS[scale])} · {_html(SCALE_WINDOWS[scale])} · 21 日准确率范围：{_html(daily_range)}</p>
        <div class="daily-grid">{daily_figures}</div>
      </section>
      <section class="content-section">
        <h2>{_html(SCALE_LABELS[scale])}指标</h2>
        <p class="section-intro">{_html(SCALE_WINDOWS[scale])} · {_format_int(summary.get('feature_count'))} 维特征</p>
        {_temporal_availability_notice(temporal)}
        <div class="metric-grid">
          <div class="metric-cell"><span class="metric-label">{_html(east_label)}</span><strong class="metric-value">{east_display}</strong><span class="metric-note">{_html(east_note)}</span></div>
          <div class="metric-cell"><span class="metric-label">线上离线一致性</span><strong class="metric-value metric-status">{_status_badge(parity_status)}</strong></div>
          <div class="metric-cell"><span class="metric-label">新旧模型对比</span><strong class="metric-value metric-status">{_status_badge(comparison_status)}</strong><span class="metric-note">{_html(comparison_reason)}</span></div>
        </div>
        {medium_limit}
      </section>
      <section class="content-section" data-horizon-section>
        <h2>时域维度明细</h2>
        <p class="section-intro">按预测时域汇总的逐项统计。</p>
        {_horizon_table(summary)}
      </section>
    </section>
    """


def _medium_term_limit_section(site: str, summary: dict[str, Any], assets: dict[str, Any]) -> str:
    if site != "hangyan":
        coverage = (summary.get("east_china") or {}).get("coverage") or {}
        if not coverage:
            return ""
        return (
            "<div class=\"callout\"><strong>中期覆盖：</strong>"
            f"{_format_int(coverage.get('complete_target_day_count'))}/{_format_int(coverage.get('expected_target_day_count'))} 个完整目标日，"
            "严格华东结果已按完整 20 批次窗口计算。</div>"
        )
    audit = summary.get("medium_term_coverage_audit") or {}
    if not audit:
        return ""
    figure = ""
    coverage_asset = assets.get("medium_term_coverage")
    if isinstance(coverage_asset, str):
        figure = (
            f"<figure class=\"figure\"><a href=\"{_html(coverage_asset)}\" target=\"_blank\"><img src=\"{_html(coverage_asset)}\" alt=\"杭研中期覆盖审计\"></a><figcaption>覆盖审计只说明数据完整性，不产生替代严格分数。</figcaption></figure>"
        )
    return (
        "<div class=\"note\"><strong>中期华东严格结果：N/A。</strong>"
        f"仅 {_format_int(audit.get('complete_target_day_count'))}/{_format_int(audit.get('expected_target_day_count'))} 个目标日满足完整批次覆盖。</div>"
        + figure
    )


def _comparison_row(scale: str, comparison: dict[str, Any]) -> str:
    status = str(comparison.get("status") or "not_recorded")
    current = comparison.get("current") or {}
    legacy = comparison.get("legacy") or {}
    delta = comparison.get("delta") or {}
    reason = str(comparison.get("reason") or "")
    return (
        "<tr>"
        f"<td><strong>{_html(SCALE_LABELS[scale])}</strong></td>"
        f"<td>{_status_badge(status)}<br><span class=\"muted\">{_html(reason)}</span></td>"
        f"<td class=\"number\">{_format_int(comparison.get('common_prediction_keys'))}</td>"
        f"<td class=\"number\">{_format_int(comparison.get('generation_rows'))}</td>"
        f"<td class=\"number\">{_format_percent(legacy.get('accuracy_pct'))}</td>"
        f"<td class=\"number\">{_format_percent(current.get('accuracy_pct'))}</td>"
        f"<td class=\"number\">{_format_signed(delta.get('accuracy_pct'), suffix=' pp')}</td>"
        f"<td class=\"number\">{_format_signed(delta.get('rmse_kw'), suffix=' kW')}</td>"
        "</tr>"
    )


def _source_paths(report_data: dict[str, Any]) -> list[str]:
    sources = report_data.get("source_paths") or {}
    paths = [str(sources.get("candidate_verification") or ""), str(sources.get("common_test") or "")]
    scales = sources.get("scales")
    if isinstance(scales, dict):
        for scale in SCALES:
            source = scales.get(scale)
            if isinstance(source, dict):
                paths.extend(str(value) for value in source.values())
    return [path for path in paths if path]


def _east_china_display(status: Any, accuracy: float | None, fallback_accuracy: float | None) -> str:
    normalized = str(status or "")
    if normalized == "applicable":
        return f"{_status_badge('applicable')} <span class=\"number\">{_format_percent(accuracy)}</span>"
    if normalized == "insufficient_coverage":
        return f"{_status_badge('insufficient_coverage')} <strong>N/A</strong>"
    if normalized == "formula_only_no_formal_window":
        return f"{_status_badge(normalized)} {_format_percent(accuracy if accuracy is not None else fallback_accuracy)}"
    return _status_badge(normalized or "not_recorded")


def _east_china_status_display(status: Any) -> str:
    normalized = str(status or "not_recorded")
    note = {
        "applicable": "严格窗口结果见分尺度页",
        "formula_only_no_formal_window": "公式视图见分尺度页",
        "insufficient_coverage": "完整窗口不足，不显示替代分数",
    }.get(normalized, "结果状态见分尺度页")
    return f"{_status_badge(normalized)}<br><span class=\"muted\">{_html(note)}</span>"


def _east_china_metric_context(status: Any) -> tuple[str, str]:
    normalized = str(status or "not_recorded")
    if normalized == "applicable":
        return "华东地区严格考核", "按本尺度完整批次窗口聚合，不用于跨尺度横比"
    if normalized == "formula_only_no_formal_window":
        return "华东地区公式视图", "最近可用预测套用华东公式，不构成严格批次考核"
    if normalized == "insufficient_coverage":
        return "华东地区严格考核", "完整窗口不足，结果为 N/A，不以最近可用值替代"
    return "华东地区考核", "评估状态未记录"


def _temporal_availability_display(temporal: dict[str, Any]) -> str:
    status = str(temporal.get("status") or "not_recorded")
    note = {
        "verified": "逐发报记录已验证",
        "unverified": "仅离线回放诊断",
        "not_required": "本尺度无需 NWP",
    }.get(status, "状态未记录")
    return f"{_status_badge(status)}<br><span class=\"muted\">{_html(note)}</span>"


def _temporal_availability_notice(temporal: dict[str, Any]) -> str:
    if str(temporal.get("status") or "") != "unverified":
        return ""
    note = str(temporal.get("note") or "逐发报 NWP 时序证据缺失。")
    return (
        '<div class="callout note"><strong>NWP 时序状态：</strong>'
        f"{_html(note)} 该尺度结果仅作离线回放诊断，不能作为正式线上性能结论。</div>"
    )


def _status_badge(status: str) -> str:
    labels = {
        "applicable": "严格结果",
        "insufficient_coverage": "覆盖不足",
        "formula_only_no_formal_window": "公式视图",
        "passed": "已通过",
        "validation_parity_only": "验证集一致性",
        "comparable_exact_shared_keys": "同键可比",
        "comparable_current_actual_rescore": "已重评分",
        "not_comparable_feature_contract_changed": "特征变更，不可比",
        "not_comparable_no_common_prediction_keys": "无共同键",
        "not_comparable_legacy_prediction_missing": "旧预测缺失",
        "not_comparable_legacy_schema_missing": "旧格式不完整",
        "not_comparable_legacy_key_contract_invalid": "旧键契约无效",
        "not_comparable_no_finite_generation_rows": "无可计算样本",
        "not_recorded": "未记录",
        "verified": "已验证",
        "unverified": "待验收",
        "not_required": "不适用",
    }
    tone = {
        "applicable": "green",
        "passed": "green",
        "comparable_exact_shared_keys": "green",
        "formula_only_no_formal_window": "amber",
        "validation_parity_only": "amber",
        "comparable_current_actual_rescore": "amber",
        "insufficient_coverage": "red",
        "not_comparable_feature_contract_changed": "neutral",
        "not_comparable_no_common_prediction_keys": "neutral",
        "not_comparable_legacy_prediction_missing": "neutral",
        "not_comparable_legacy_schema_missing": "neutral",
        "not_comparable_legacy_key_contract_invalid": "neutral",
        "not_comparable_no_finite_generation_rows": "neutral",
        "verified": "green",
        "unverified": "amber",
        "not_required": "neutral",
    }.get(status, "neutral")
    return f"<span class=\"status status-{tone}\">{_html(labels.get(status, status or '未记录'))}</span>"


def _number_or_none(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _format_number(value: Any, *, digits: int = 2) -> str:
    number = _number_or_none(value)
    return "N/A" if number is None else f"{number:.{digits}f}"


def _format_percent(value: Any, *, digits: int = 2) -> str:
    number = _number_or_none(value)
    return "N/A" if number is None else f"{number:.{digits}f}%"


def _format_signed(value: Any, *, suffix: str = "") -> str:
    number = _number_or_none(value)
    return "N/A" if number is None else f"{number:+.2f}{suffix}"


def _format_int(value: Any) -> str:
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return "N/A"


def _format_datetime(value: Any) -> str:
    if not value:
        return "N/A"
    try:
        parsed = pd.Timestamp(value)
    except (TypeError, ValueError):
        return str(value)
    return parsed.strftime("%Y-%m-%d %H:%M UTC")


def _html(value: str) -> str:
    return escape(value, quote=True)
