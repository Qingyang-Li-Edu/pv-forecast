"""从数据集中生成在线推理请求样例。

为 2 个站点 × 5 个尺度各生成一份 `inputs/request/{site}_{scale}_request.json`，
内容取自测试集中一个完整的发报窗口，字段严格按模型 manifest 的
`required_request_columns` 对齐，因此可以直接送入在线推理入口。

模型重训后请求格式可能变化（列集合、prediction_length、freq 都由 manifest
决定），重新运行本脚本即可刷新样例。

用法：
    python scripts/make_request_samples.py
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pandas as pd

from solar_power_forecast.inference.model_package_manifest import load_model_manifest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "20260730_retrain_v2"
SITES = ("hangyan", "stanford")
SCALES = ("single_point", "ultra_short", "day_ahead", "short_term", "medium_term")


def _model_dir(site: str, scale: str) -> Path:
    return PROJECT_ROOT / "outputs" / "candidates" / RUN_ID / "lightgbm" / scale / site / "model"


def _pick_window(frame: pd.DataFrame, manifest) -> pd.DataFrame:
    """挑一个行数完整、且落在发电时段内的发报窗口。"""
    candidates = frame[frame["split"] == "test"] if "split" in frame else frame
    horizons = {int(v) for v in manifest.horizon_minutes}
    for _, group in candidates.groupby("issue_time", sort=True):
        if len(group) != manifest.prediction_length:
            continue
        if {int(v) for v in group["horizon_min"]} != horizons:
            continue
        if "is_generation_time" in group and not group["is_generation_time"].astype(bool).any():
            continue
        return group.sort_values(["target_time", "horizon_min"])
    raise ValueError("找不到完整的发报窗口")


def _to_records(frame: pd.DataFrame) -> list[dict]:
    records = []
    for row in frame.to_dict("records"):
        clean = {}
        for key, value in row.items():
            if isinstance(value, pd.Timestamp):
                clean[key] = value.isoformat()
            elif pd.isna(value):
                clean[key] = None
            elif hasattr(value, "item"):
                clean[key] = value.item()
            else:
                clean[key] = value
        records.append(clean)
    return records


def build_request(site: str, scale: str) -> dict:
    manifest = load_model_manifest(_model_dir(site, scale))
    dataset = PROJECT_ROOT / "data" / site / "dataset" / f"{scale}.csv"
    frame = pd.read_csv(dataset, parse_dates=["issue_time", "target_time"])

    window = _pick_window(frame, manifest)
    columns = list(dict.fromkeys(manifest.required_request_columns))
    missing = [c for c in columns if c not in window.columns]
    if missing:
        raise ValueError(f"{site}/{scale} 数据集缺少 manifest 要求的列: {missing}")

    request_id = str(uuid4())
    return {
        "request_id": request_id,
        "request_time": datetime.now(timezone.utc).isoformat(),
        "plant_id": manifest.plant_id or site,
        "task": {
            "task_type": "pv_power_forecast",
            "forecast_type": "point",
            "forecast_scale": manifest.scale_name,
            "prediction_length": manifest.prediction_length,
            "freq": manifest.freq,
        },
        "history_features": _to_records(window[columns]),
        "trace": {
            "source_system": "make_request_samples",
            "trace_id": request_id,
            "schema_version": "pv_power_forecast.v1",
        },
    }


def main() -> None:
    out_dir = PROJECT_ROOT / "inputs" / "request"
    out_dir.mkdir(parents=True, exist_ok=True)
    for site in SITES:
        for scale in SCALES:
            payload = build_request(site, scale)
            path = out_dir / f"{site}_{scale}_request.json"
            path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            size_kb = path.stat().st_size / 1024
            print(f"{path.relative_to(PROJECT_ROOT)}  {len(payload['history_features'])} 行  {size_kb:.0f} KB")


if __name__ == "__main__":
    main()
