from __future__ import annotations

from html.parser import HTMLParser
import json
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pandas as pd
import pytest

import solar_power_forecast.reporting.html_report as candidate_report_module
from solar_power_forecast.reporting import generate_candidate_reports, generate_site_report


RUN_ID = "report-fixture-v1"
SCALES = ("single_point", "ultra_short", "day_ahead", "short_term", "medium_term")


class _ResourceParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.resources: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag not in {"a", "img", "link", "script"}:
            return
        values = dict(attrs)
        for name in ("href", "src"):
            value = values.get(name)
            if value:
                self.resources.append(value)


def _prediction_records() -> pd.DataFrame:
    issue = pd.Timestamp("2026-04-20 08:00:00")
    rows = []
    for horizon in (15, 30):
        rows.append(
            {
                "issue_time": issue,
                "target_time": issue + pd.Timedelta(minutes=horizon),
                "horizon_min": horizon,
                "target": 20.0,
                "pred_power": 19.0,
                "pred_p10": 15.0,
                "pred_p90": 25.0,
                "is_generation_time": True,
            }
        )
    return pd.DataFrame(rows)


def _metric_summary() -> dict[str, float | int]:
    return {
        "n_rows": 2,
        "rmse_kw": 1.0,
        "accuracy_pct": 95.0,
        "interval_coverage": 0.8,
        "mean_interval_width_kw": 10.0,
    }


def _write_package(
    root: Path,
    *,
    scale: str,
    records: pd.DataFrame | None = None,
) -> None:
    package = root / "candidates" / RUN_ID / "lightgbm" / scale / "hangyan"
    artifacts = package / "artifacts"
    model = package / "model"
    artifacts.mkdir(parents=True)
    model.mkdir()

    package_records = records.copy() if records is not None else _prediction_records()
    package_records.to_parquet(artifacts / "prediction_records.parquet", index=False)
    (artifacts / "feature_importance.csv").write_text(
        "feature,importance_gain\nsignal,1.0\n",
        encoding="utf-8",
    )

    metrics: dict[str, object] = {
        "raw_generation_time": _metric_summary(),
        "east_china_rule": {
            "status": "applicable",
            "selection": "fixture",
            "summary": _metric_summary(),
            "coverage": {},
        },
        "latest_available": {"summary": _metric_summary()},
        "horizon_curve": [
            {"horizon_min": 15, **_metric_summary()},
            {"horizon_min": 30, **_metric_summary()},
        ],
    }
    if scale == "medium_term":
        metrics["east_china_rule"] = {
            "status": "insufficient_coverage",
            "selection": "fixture",
            "summary": {**_metric_summary(), "n_rows": 0, "accuracy_pct": None},
            "coverage": {},
        }
        metrics["medium_term_coverage_audit"] = {
            "complete_target_day_count": 1,
            "expected_target_day_count": 2,
            "complete_batch_count": 20,
            "expected_batch_count": 40,
            "daily": [
                {"date": "2026-04-20", "complete_batches": 20},
                {"date": "2026-04-21", "complete_batches": 0},
            ],
        }
    (artifacts / "metrics.json").write_text(
        json.dumps(metrics),
        encoding="utf-8",
    )
    (model / "model_manifest.json").write_text(
        json.dumps(
            {
                "architecture": "single_model",
                "prediction_length": 2,
                "required_feature_columns": ["signal"],
                "capacity_kw": 100.0,
            }
        ),
        encoding="utf-8",
    )


def _write_report_fixture(
    tmp_path: Path,
    *,
    records: pd.DataFrame | None = None,
) -> tuple[Path, Path]:
    output_root = tmp_path / "outputs"
    for scale in SCALES:
        _write_package(output_root, scale=scale, records=records)

    candidate_root = output_root / "candidates" / RUN_ID
    (candidate_root / "evaluation").mkdir(parents=True)
    (candidate_root / "evaluation" / "candidate_verification.json").write_text(
        json.dumps(
            {
                "packages": [
                    {
                        "site": "hangyan",
                        "scale": scale,
                        "checks": {
                            "online_offline_parity": {
                                "status": (
                                    "validation_parity_only"
                                    if scale == "medium_term"
                                    else "passed"
                                )
                            }
                        },
                    }
                    for scale in SCALES
                ]
            }
        ),
        encoding="utf-8",
    )
    common_test = {
        "selection": "latest_issue_per_target_time",
        "common_target_times": 2,
        "generation_target_times": 2,
        "metrics": [{"scale": scale, **_metric_summary()} for scale in SCALES],
    }
    common_path = candidate_root / "evaluation" / "hangyan" / "common_test_metrics.json"
    common_path.parent.mkdir()
    common_path.write_text(json.dumps(common_test), encoding="utf-8")

    current_path = output_root / "models" / "current.json"
    current_path.parent.mkdir()
    current_path.write_text(json.dumps({"run_id": RUN_ID}), encoding="utf-8")

    legacy_root = tmp_path / "legacy"
    for scale in ("single_point", "ultra_short"):
        legacy_path = legacy_root / scale / "hangyan" / "artifacts" / "forecast.parquet"
        legacy_path.parent.mkdir(parents=True)
        _prediction_records().to_parquet(legacy_path, index=False)
    return output_root, legacy_root


def _multiple_issue_records() -> pd.DataFrame:
    rows = []
    for issue, horizons in (
        (pd.Timestamp("2026-04-20 08:00:00"), (15, 30)),
        (pd.Timestamp("2026-04-20 08:30:00"), (15,)),
        (pd.Timestamp("2026-04-21 08:00:00"), (15, 30)),
    ):
        for horizon in horizons:
            rows.append(
                {
                    "issue_time": issue,
                    "target_time": issue + pd.Timedelta(minutes=horizon),
                    "horizon_min": horizon,
                    "target": float(20 + horizon / 10),
                    "pred_power": float(19 + horizon / 10),
                    "pred_p10": float(15 + horizon / 10),
                    "pred_p90": float(25 + horizon / 10),
                    "is_generation_time": bool(issue.minute == 0),
                }
            )
    return pd.DataFrame(rows)


def _asset_references(value: object) -> list[str]:
    if isinstance(value, str):
        return [value] if value.startswith("assets/") else []
    if isinstance(value, list):
        return [item for child in value for item in _asset_references(child)]
    if isinstance(value, dict):
        return [item for child in value.values() for item in _asset_references(child)]
    return []


def _local_html_resources(path: Path) -> list[str]:
    parser = _ResourceParser()
    parser.feed(path.read_text(encoding="utf-8"))
    return [
        resource
        for resource in parser.resources
        if not resource.startswith(("#", "data:", "http:", "https:", "mailto:", "javascript:"))
        and urlsplit(resource).path
    ]


def _javascript_payload(path: Path) -> dict[str, object]:
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if " = " in line]
    assert lines, path
    payload = lines[-1].split(" = ", 1)[1].rstrip(";")
    return json.loads(payload)


def _curve_index_entries(index: dict[str, object]) -> list[dict[str, object]]:
    scale = str(index["scale"])
    expected = index["expected_point_count"]
    entries: list[dict[str, object]] = []
    for raw in index["entries"]:
        assert isinstance(raw, list)
        issue_time, point_count, is_complete, has_generation_time = raw
        issue_date = str(issue_time)[:10]
        entries.append(
            {
                "issue_time": str(issue_time),
                "point_count": int(point_count),
                "is_complete": bool(is_complete),
                "has_generation_time": bool(has_generation_time),
                "part": f"assets/curves/{scale}/{issue_date}.js",
                "expected_point_count": expected,
            }
        )
    return entries


def test_report_generation_rejects_a_run_that_is_not_current(tmp_path: Path) -> None:
    output_root = tmp_path / "outputs"
    current_path = output_root / "models" / "current.json"
    current_path.parent.mkdir(parents=True)
    current_path.write_text(json.dumps({"run_id": RUN_ID}), encoding="utf-8")

    with pytest.raises(ValueError, match="Current model pointer"):
        generate_candidate_reports(run_id="another-run", output_root=output_root)


def test_generate_candidate_reports_allows_missing_current_pointer(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    output_root = tmp_path / "outputs"
    calls: list[dict[str, object]] = []

    def fake_generate_site_report(**kwargs: object) -> dict[str, Path]:
        calls.append(kwargs)
        site = str(kwargs["site"])
        return {
            "html": tmp_path / f"{site}.html",
            "data": tmp_path / f"{site}.json",
            "assets": tmp_path / site,
        }

    monkeypatch.setattr(candidate_report_module, "generate_site_report", fake_generate_site_report)

    paths = generate_candidate_reports(run_id=RUN_ID, output_root=output_root)

    assert set(paths) == {"hangyan", "stanford"}
    assert [call["site"] for call in calls] == ["hangyan", "stanford"]
    assert all(call["current_pointer"] is None for call in calls)
    assert not (output_root / "models" / "current.json").exists()


def test_site_report_allows_offline_candidate_without_current_pointer(tmp_path: Path) -> None:
    output_root, legacy_root = _write_report_fixture(tmp_path)
    current_path = output_root / "models" / "current.json"
    current_path.unlink()

    paths = generate_site_report(
        run_id=RUN_ID,
        site="hangyan",
        output_root=output_root,
        report_root=tmp_path / "reports",
        legacy_root=legacy_root,
    )

    report_data = json.loads(paths["data"].read_text(encoding="utf-8"))
    assert report_data["model_pointer"] is None
    assert report_data["report_context"]["mode"] == "offline_candidate_diagnostic"
    html = paths["html"].read_text(encoding="utf-8")
    assert "离线候选诊断" in html
    assert "不创建或修改模型指针" in html
    assert not current_path.exists()


def test_site_report_rejects_mismatched_current_pointer_before_writing(tmp_path: Path) -> None:
    output_root, legacy_root = _write_report_fixture(tmp_path)
    current_path = output_root / "models" / "current.json"
    current_path.write_text(json.dumps({"run_id": "another-run"}), encoding="utf-8")
    report_root = tmp_path / "reports"

    with pytest.raises(ValueError, match="Current model pointer"):
        generate_site_report(
            run_id=RUN_ID,
            site="hangyan",
            output_root=output_root,
            report_root=report_root,
            legacy_root=legacy_root,
        )

    assert not report_root.exists()


def test_hangyan_report_preserves_coverage_and_local_asset_contract(tmp_path: Path) -> None:
    output_root, legacy_root = _write_report_fixture(tmp_path)

    paths = generate_site_report(
        run_id=RUN_ID,
        site="hangyan",
        output_root=output_root,
        report_root=tmp_path / "reports",
        legacy_root=legacy_root,
    )

    report_data = json.loads(paths["data"].read_text(encoding="utf-8"))
    medium = report_data["scale_summaries"]["medium_term"]
    assert report_data["run_id"] == RUN_ID
    assert report_data["comparisons"]["single_point"]["status"] == (
        "not_comparable_feature_contract_changed"
    )
    assert report_data["comparisons"]["ultra_short"]["status"] == (
        "not_comparable_feature_contract_changed"
    )
    assert medium["east_china"]["status"] == "insufficient_coverage"
    assert medium["medium_term_coverage_audit"]["complete_target_day_count"] == 1
    assert medium["medium_term_coverage_audit"]["expected_batch_count"] == 40

    html = paths["html"].read_text(encoding="utf-8")
    assert "杭研中期严格华东结果：N/A。" in html
    assert "1/2 个目标日满足 20/20 批次" in html
    assert "20/40" in html

    for reference in _asset_references(report_data["assets"]):
        assert (paths["html"].parent / reference).is_file()
    for resource in _local_html_resources(paths["html"]):
        resolved = paths["html"].parent / unquote(urlsplit(resource).path)
        assert resolved.is_file(), resource

    stale_case = paths["assets"] / "case_single_point.png"
    stale_case.write_bytes(b"obsolete")
    generate_site_report(
        run_id=RUN_ID,
        site="hangyan",
        output_root=output_root,
        report_root=tmp_path / "reports",
        legacy_root=legacy_root,
    )
    assert not stale_case.exists()


def test_report_writes_six_tabs_and_local_cloud_assets(tmp_path: Path) -> None:
    output_root, legacy_root = _write_report_fixture(tmp_path)
    paths = generate_site_report(
        run_id=RUN_ID,
        site="hangyan",
        output_root=output_root,
        report_root=tmp_path / "reports",
        legacy_root=legacy_root,
    )

    html = paths["html"].read_text(encoding="utf-8")
    assert html.count('role="tab"') == 6
    assert html.count('role="tabpanel"') == 6
    assert 'href="assets/report.css"' in html
    assert 'src="assets/report.js"' in html
    assert 'src="report_data.js"' in html
    assert 'src="assets/curves/' not in html
    assert "五尺度 21 日逐日对比矩阵" in html
    assert "data-curve-issue-time" in html
    assert "data-curve-position" in html
    assert "http://" not in html
    assert "https://" not in html
    assert "data:image" not in html

    assets_dir = paths["html"].parent / "assets"
    assert (assets_dir / "report.css").is_file()
    assert (assets_dir / "report.js").is_file()
    assert (assets_dir / "hero-cloud.jpg").is_file()
    css = (assets_dir / "report.css").read_text(encoding="utf-8")
    script = (assets_dir / "report.js").read_text(encoding="utf-8")
    assert 'url("hero-cloud.jpg")' in css
    assert "http://" not in css
    assert "https://" not in css
    assert "fetch(" not in script
    assert "syncCurveBrowsers" in script
    assert "normalizeCurveEntries" in script
    assert "dpr = Math.min(2" in script


def test_report_uses_common_test_only_for_five_scale_comparison(tmp_path: Path) -> None:
    output_root, legacy_root = _write_report_fixture(tmp_path)
    common_path = (
        output_root
        / "candidates"
        / RUN_ID
        / "evaluation"
        / "hangyan"
        / "common_test_metrics.json"
    )
    common_test = json.loads(common_path.read_text(encoding="utf-8"))
    common_test["metrics"] = [
        {
            "scale": scale,
            "n_rows": 20 + index,
            "rmse_kw": 2.0 + index,
            "accuracy_pct": 71.0 + index,
            "interval_coverage": 0.7,
            "mean_interval_width_kw": 10.0,
        }
        for index, scale in enumerate(SCALES)
    ]
    common_path.write_text(json.dumps(common_test), encoding="utf-8")

    short_metrics_path = (
        output_root
        / "candidates"
        / RUN_ID
        / "lightgbm"
        / "short_term"
        / "hangyan"
        / "artifacts"
        / "metrics.json"
    )
    short_metrics = json.loads(short_metrics_path.read_text(encoding="utf-8"))
    short_metrics["east_china_rule"]["summary"]["accuracy_pct"] = 99.0
    short_metrics_path.write_text(json.dumps(short_metrics), encoding="utf-8")

    day_ahead_metrics_path = (
        output_root
        / "candidates"
        / RUN_ID
        / "lightgbm"
        / "day_ahead"
        / "hangyan"
        / "artifacts"
        / "metrics.json"
    )
    day_ahead_metrics = json.loads(day_ahead_metrics_path.read_text(encoding="utf-8"))
    day_ahead_metrics["east_china_rule"]["status"] = "formula_only_no_formal_window"
    day_ahead_metrics_path.write_text(json.dumps(day_ahead_metrics), encoding="utf-8")

    paths = generate_site_report(
        run_id=RUN_ID,
        site="hangyan",
        output_root=output_root,
        report_root=tmp_path / "reports",
        legacy_root=legacy_root,
    )

    html = paths["html"].read_text(encoding="utf-8")
    kpi_bar = html.split('<nav class="kpi-bar"', 1)[1].split("</nav>", 1)[0]
    overview = html.split('<section id="tab-overview"', 1)[1].split(
        '<section id="tab-single_point"', 1
    )[0]

    assert "五尺度共同测试集主比较" in overview
    assert "指标分工" in overview
    assert "共同测试集准确率" not in overview
    assert "共同准确率" in overview
    assert "华东地区考核状态" in overview
    assert "严格窗口结果见分尺度页" in overview
    assert "公式视图见分尺度页" in overview
    assert "99.00%" not in kpi_bar
    assert "99.00%" not in overview
    assert "71.00%" in kpi_bar
    assert "75.00%" in kpi_bar
    assert "每个目标时刻取最近一次可用发报" in kpi_bar
    assert "华东地区严格考核" in html
    assert "按本尺度完整批次窗口聚合，不用于跨尺度横比" in html
    assert "华东地区公式视图" in html
    assert "最近可用预测套用华东公式，不构成严格批次考核" in html
    assert "共同测试集准确率" in html
    assert "五尺度统一横向比较口径" in html


def test_report_marks_long_horizon_nwp_without_issued_time_evidence_as_diagnostic(tmp_path: Path) -> None:
    output_root, legacy_root = _write_report_fixture(tmp_path)
    verification_path = output_root / "candidates" / RUN_ID / "evaluation" / "candidate_verification.json"
    verification = json.loads(verification_path.read_text(encoding="utf-8"))
    verification["status"] = "failed"
    short = next(
        package
        for package in verification["packages"]
        if package["site"] == "hangyan" and package["scale"] == "short_term"
    )
    short["checks"]["nwp_temporal_contract"] = {
        "ok": False,
        "errors": ["long-horizon dataset lacks nwp_temporal_contract evidence"],
    }
    short_manifest = (
        output_root
        / "candidates"
        / RUN_ID
        / "lightgbm"
        / "short_term"
        / "hangyan"
        / "model"
        / "model_manifest.json"
    )
    manifest = json.loads(short_manifest.read_text(encoding="utf-8"))
    manifest["required_feature_columns"].append("nwp_cloud_cover")
    short_manifest.write_text(json.dumps(manifest), encoding="utf-8")
    verification_path.write_text(json.dumps(verification), encoding="utf-8")

    paths = generate_site_report(
        run_id=RUN_ID,
        site="hangyan",
        output_root=output_root,
        report_root=tmp_path / "reports",
        legacy_root=legacy_root,
    )

    report_data = json.loads(paths["data"].read_text(encoding="utf-8"))
    assert report_data["release_qualification"]["status"] == "nwp_temporal_unverified"
    temporal = report_data["scale_summaries"]["short_term"]["temporal_availability"]
    assert temporal["status"] == "unverified"
    assert "当前候选未提供逐发报 NWP 版本记录" in temporal["note"]
    assert "long-horizon dataset lacks nwp_temporal_contract evidence" not in temporal["note"]
    assert report_data["report_contract"]["weather_source_note"]
    html = paths["html"].read_text(encoding="utf-8")
    assert "长时域时序待验收" in html
    assert "仅作离线回放诊断" in html
    assert "NWP 时序状态" in html
    assert "当前候选未提供逐发报 NWP 版本记录" in html
    assert "weather_obs.csv 由 Open-Meteo Historical Weather API 获取" in html
    assert "weather_nwp.csv 由 Open-Meteo Historical Forecast API 的 ecmwf_ifs 获取" in html
    assert "请求链路没有将未来观测写入当前 NWP 输入" in html
    assert "两类请求独立执行" in html
    assert "数值或字节相同，单独不能作为数据泄露证据" in html
    assert "long-horizon dataset lacks nwp_temporal_contract evidence" not in html


def test_curve_assets_include_every_issue_and_replay_rows_losslessly(tmp_path: Path) -> None:
    records = _multiple_issue_records()
    output_root, legacy_root = _write_report_fixture(tmp_path, records=records)
    paths = generate_site_report(
        run_id=RUN_ID,
        site="hangyan",
        output_root=output_root,
        report_root=tmp_path / "reports",
        legacy_root=legacy_root,
    )

    report_root = paths["html"].parent
    index = _javascript_payload(report_root / "assets" / "curves" / "single_point" / "index.js")
    assert index["entry_format"] == [
        "issue_time",
        "point_count",
        "is_complete",
        "has_generation_time",
    ]
    entries = _curve_index_entries(index)
    source = records.sort_values(["issue_time", "horizon_min", "target_time"])
    expected_issues = [value.isoformat() for value in source["issue_time"].drop_duplicates()]
    assert [entry["issue_time"] for entry in entries] == expected_issues
    assert len(entries) == len(expected_issues)
    assert any(not entry["is_complete"] for entry in entries)
    assert any(not entry["has_generation_time"] for entry in entries)

    selected = next(entry for entry in entries if not entry["is_complete"])
    part = _javascript_payload(report_root / selected["part"])
    actual_points = part["issues"][selected["issue_time"]]
    source_curve = source.loc[source["issue_time"] == pd.Timestamp(selected["issue_time"])]
    expected_points = [
        [
            row.target_time.isoformat(),
            int(row.horizon_min),
            float(row.target),
            float(row.pred_power),
            float(row.pred_p10),
            float(row.pred_p90),
            bool(row.is_generation_time),
        ]
        for row in source_curve.itertuples(index=False)
    ]
    assert actual_points == expected_points
    assert index["default_issue_time"] in expected_issues
