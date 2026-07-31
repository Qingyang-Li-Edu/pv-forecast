"""Command-line entry points for PV forecasting."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

import pandas as pd
import typer
import yaml
from rich.console import Console
from rich.table import Table

from solar_power_forecast.configs import DatasetBuildConfig, PipelineConfig
from solar_power_forecast.data import (
    build_day_ahead_dataset,
    build_ultra_short_dataset,
    fetch_open_meteo_archive,
)
from solar_power_forecast.data.sky_image_features import (
    build_timestamped_image_index,
    image_feature_cache_lock,
    inspect_fisheye_image,
    stream_physical_image_features,
    validate_image_feature_cache,
)
from solar_power_forecast.data.weather_download import fetch_open_meteo_nwp
from solar_power_forecast.data.ingest_pipeline import load_ingest_config, run_ingest, run_pipeline
from solar_power_forecast.evaluation import (
    resolve_candidate_common_test_inputs,
    write_common_test_evaluation,
)
from solar_power_forecast.evaluation.release_validation import (
    promote_candidate,
    write_candidate_verification,
)
from solar_power_forecast.pipeline.training_pipeline import MultiScaleForecastRunner, PVForecastPipeline

app = typer.Typer(help="Multi-scale PV power forecasting CLI.")
console = Console()
logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
_EXTERNAL_DRIVE_ROOT = Path("/Volumes/ExtDrive")
_FISHEYE_INSPECTION_CANDIDATE_ROOT = Path("/private/tmp").resolve()


def _path_is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _fisheye_inspection_output_dir(output_dir: Path) -> Path:
    """Reject repository, formal artifact, and raw-data output trees."""
    target = output_dir.expanduser().resolve()
    project_root = Path(__file__).resolve().parents[2]
    protected_roots = [
        project_root,
        _EXTERNAL_DRIVE_ROOT.resolve(),
    ]
    for env_name in ("SOLAR_DATA_ROOT", "SOLAR_OUTPUT_ROOT", "RAW_DATA_ROOT"):
        configured_root = os.environ.get(env_name)
        if configured_root:
            protected_roots.append(Path(configured_root).expanduser().resolve())
    for root in protected_roots:
        if _path_is_within(target, root):
            raise ValueError(f"inspect-fisheye output directory must be outside protected path: {root}")
    if target == _FISHEYE_INSPECTION_CANDIDATE_ROOT or not _path_is_within(
        target,
        _FISHEYE_INSPECTION_CANDIDATE_ROOT,
    ):
        raise ValueError("inspect-fisheye output directory must be under /private/tmp")
    if target.exists() and not target.is_dir():
        raise ValueError(f"inspect-fisheye output path must be a directory: {target}")
    if target.exists() and any(target.iterdir()):
        raise ValueError(f"inspect-fisheye output directory must be empty: {target}")
    return target


def _metric_summary(metrics: dict, section_name: str) -> dict:
    section = metrics.get(section_name) or {}
    if not isinstance(section, dict):
        return {}
    summary = section.get("summary")
    return summary if isinstance(summary, dict) else section


def _current_metric_rows(metrics: dict) -> list[tuple[str, object]]:
    sections = (
        ("raw_generation_time", _metric_summary(metrics, "raw_generation_time")),
        ("east_china_rule", _metric_summary(metrics, "east_china_rule")),
        (
            "latest_available",
            _metric_summary(metrics, "latest_available"),
        ),
    )
    rows: list[tuple[str, object]] = []
    for label, summary in sections:
        for metric_name in ("rmse_kw", "accuracy_pct", "n_rows"):
            if metric_name in summary:
                rows.append((f"{label}.{metric_name}", summary[metric_name]))
    return rows


def _format_metric(value: object, *, precision: int = 6) -> str:
    if isinstance(value, float):
        return f"{value:.{precision}f}"
    return str(value)


@app.command("run-config")
def run_config(
    config_path: Path = typer.Argument(..., help="YAML pipeline config path."),
) -> None:
    """Train and evaluate a single scale from a YAML PipelineConfig."""

    config = PipelineConfig.from_yaml(config_path)
    result = PVForecastPipeline(config).run()

    table = Table(title=f"PV Forecast — {result.site_name} / {result.scale_name}")
    table.add_column("Key")
    table.add_column("Value", justify="right")
    metrics = result.metrics or {}
    table.add_row("run_id", result.run_id)
    for key, value in _current_metric_rows(metrics):
        table.add_row(key, _format_metric(value))
    table.add_row("output_dir", str(result.output_dir))
    if result.prediction_records_csv_path:
        table.add_row("prediction_records_csv", str(result.prediction_records_csv_path))
    if result.prediction_records_parquet_path:
        table.add_row("prediction_records_parquet", str(result.prediction_records_parquet_path))
    if result.model_path:
        table.add_row("model", str(result.model_path))
    console.print(table)


@app.command("multi-run")
def multi_run(
    config_paths: list[Path] = typer.Argument(..., help="One or more YAML pipeline config paths."),
) -> None:
    """Train and evaluate multiple scales from YAML PipelineConfigs."""

    runner = MultiScaleForecastRunner(config_paths)
    results = runner.run()

    table = Table(title="Multi-scale PV Forecast")
    table.add_column("Key")
    table.add_column("Run ID")
    table.add_column("RMSE", justify="right")
    table.add_column("East China", justify="right")
    table.add_column("Latest Available", justify="right")
    table.add_column("Output")
    for key, result in results.items():
        metrics = result.metrics or {}
        raw = _metric_summary(metrics, "raw_generation_time")
        east_china = _metric_summary(metrics, "east_china_rule")
        latest = _metric_summary(metrics, "latest_available")
        table.add_row(
            key,
            result.run_id,
            _format_metric(raw.get("rmse_kw", ""), precision=4),
            _format_metric(east_china.get("accuracy_pct", ""), precision=4),
            _format_metric(latest.get("accuracy_pct", ""), precision=4),
            str(result.output_dir),
        )
    console.print(table)


@app.command("evaluate-common-test")
def evaluate_common_test(
    run_id: str = typer.Argument(..., help="Candidate training run identifier."),
    site: str = typer.Argument(..., help="Candidate site name."),
    output_root: Path = typer.Option(Path("outputs"), help="Candidate output root."),
) -> None:
    """Write five-scale common-test metrics for one completed candidate site."""

    records_by_scale, capacity_kw = resolve_candidate_common_test_inputs(
        run_id=run_id,
        site=site,
        output_root=output_root,
    )
    paths = write_common_test_evaluation(
        records_by_scale,
        run_id=run_id,
        site=site,
        capacity_kw=capacity_kw,
        output_root=output_root,
    )
    table = Table(title=f"Common Test - {site}")
    table.add_column("Key")
    table.add_column("Value")
    table.add_row("run_id", run_id)
    table.add_row("capacity_kw", _format_metric(capacity_kw))
    table.add_row("metrics_csv", str(paths["csv"]))
    table.add_row("metrics_json", str(paths["json"]))
    console.print(table)
    console.print(f"metrics_csv={paths['csv']}")
    console.print(f"metrics_json={paths['json']}")


@app.command("verify-candidate")
def verify_candidate(
    run_id: str = typer.Argument(..., help="Candidate training run identifier."),
    output_root: Path = typer.Option(Path("outputs"), help="Candidate output root."),
    tolerance_kw: float = typer.Option(1e-10, help="Maximum online/offline difference in kW."),
) -> None:
    """Verify the fixed ten-package candidate release contract."""

    report, path = write_candidate_verification(
        run_id=run_id,
        output_root=output_root,
        tolerance_kw=tolerance_kw,
    )
    console.print(f"status={report['status']}")
    console.print(f"report={path}")
    if report["status"] != "passed":
        raise typer.Exit(code=1)


@app.command("promote-candidate")
def promote_candidate_command(
    run_id: str = typer.Argument(..., help="Candidate training run identifier."),
    output_root: Path = typer.Option(Path("outputs"), help="Candidate output root."),
    tolerance_kw: float = typer.Option(1e-10, help="Maximum online/offline difference in kW."),
) -> None:
    """Publish a fully verified candidate as the current model version."""

    try:
        _payload, path = promote_candidate(
            run_id=run_id,
            output_root=output_root,
            tolerance_kw=tolerance_kw,
        )
    except (FileNotFoundError, ValueError) as exc:
        console.print(f"status=failed\nreason={exc}")
        raise typer.Exit(code=1) from exc
    console.print(f"current_model={path}")


@app.command("generate-report")
def generate_report(
    run_id: str = typer.Argument(..., help="Explicit candidate run identifier."),
    output_root: Path = typer.Option(Path("outputs"), help="Candidate output root."),
    report_root: Optional[Path] = typer.Option(
        None,
        help="Report root. Defaults to outputs/reports/<run_id>.",
    ),
    legacy_root: Path = typer.Option(
        Path("archive/legacy/2026-07-29_pre_retrain/pipeline_run/outputs/lightgbm"),
        help="Archived legacy prediction root used for controlled comparisons.",
    ),
) -> None:
    """Generate static HTML reports and PNG charts for one explicit candidate."""

    from solar_power_forecast.reporting import generate_candidate_reports

    paths = generate_candidate_reports(
        run_id=run_id,
        output_root=output_root,
        report_root=report_root,
        legacy_root=legacy_root,
    )
    for site, site_paths in paths.items():
        console.print(f"site={site}")
        console.print(f"html={site_paths['html']}")
        console.print(f"report_data={site_paths['data']}")


@app.command("fetch-weather")
def fetch_weather(
    config_path: Path = typer.Argument(..., help="YAML dataset-build config path."),
    spatial_mode: str = typer.Option("auto", help="Spatial averaging: auto | single | quad."),
) -> None:
    """Fetch historical weather (observations) from Open-Meteo for a dataset-build config's site."""

    config = DatasetBuildConfig.from_yaml(config_path)
    site = config.raw["site"]
    weather_cfg = config.raw.get("weather_fetch") or {}
    summary = fetch_open_meteo_archive(
        latitude=float(site["latitude"]),
        longitude=float(site["longitude"]),
        start_date=str(weather_cfg.get("start_date") or config.raw["time"]["start"]),
        end_date=str(weather_cfg.get("end_date") or config.raw["time"]["end"]),
        output_path=config.raw["paths"]["weather_source_path"],
        timezone=str(config.raw["project"].get("timezone", "UTC")),
        hourly_vars=weather_cfg.get("hourly_vars"),
        spatial_mode=spatial_mode,
    )
    table = Table(title=f"Open-Meteo Weather Fetch — {config.site_name}")
    table.add_column("Key")
    table.add_column("Value", justify="right")
    for key, value in summary.items():
        table.add_row(key, str(value))
    console.print(table)


@app.command("fetch-nwp")
def fetch_nwp(
    config_path: Path = typer.Argument(..., help="YAML dataset-build config path."),
    spatial_mode: str = typer.Option("auto", help="Spatial averaging: auto | single | quad."),
    model: str = typer.Option("ecmwf_ifs", help="NWP model (ecmwf_ifs recommended; best_match returns null before 2018)."),
) -> None:
    """Fetch an NWP source series; it is not an issued-forecast training table."""

    config = DatasetBuildConfig.from_yaml(config_path)
    site = config.raw["site"]
    nwp_cfg = config.raw.get("nwp_fetch") or config.raw.get("weather_fetch") or {}
    nwp_output = config.raw["paths"].get("weather_nwp_path") or str(
        Path(config.raw["paths"]["weather_source_path"]).parent / "weather_nwp.csv"
    )
    summary = fetch_open_meteo_nwp(
        latitude=float(site["latitude"]),
        longitude=float(site["longitude"]),
        start_date=str(nwp_cfg.get("start_date") or config.raw["time"]["start"]),
        end_date=str(nwp_cfg.get("end_date") or config.raw["time"]["end"]),
        output_path=nwp_output,
        timezone=str(config.raw["project"].get("timezone", "UTC")),
        hourly_vars=nwp_cfg.get("hourly_vars"),
        model=model,
        spatial_mode=spatial_mode,
    )
    table = Table(title=f"Open-Meteo NWP Fetch — {config.site_name}")
    table.add_column("Key")
    table.add_column("Value", justify="right")
    for key, value in summary.items():
        table.add_row(key, str(value))
    console.print(table)


@app.command("extract-image-features")
def extract_image_features(
    config_path: Path = typer.Argument(..., help="YAML single_point or ultra_short dataset-build config path."),
    force: bool = typer.Option(True, "--force/--reuse", help="Recompute features from source images or reuse a valid cache."),
) -> None:
    """Build the shared physical cloud-feature cache from external source images."""

    config = DatasetBuildConfig.from_yaml(config_path)
    image_cfg = config.raw.get("image") or {}
    if not image_cfg.get("enabled", True):
        raise typer.BadParameter("image.enabled must be true for image feature extraction")
    source_config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    source_template = (source_config.get("image") or {}).get("source_dir")
    if (
        isinstance(source_template, str)
        and "${raw_data_root}" in source_template
        and not os.environ.get("RAW_DATA_ROOT")
    ):
        raise typer.BadParameter(
            "extract-image-features requires RAW_DATA_ROOT for the external source-image directory"
        )
    source_dir = Path(image_cfg["source_dir"])
    if not source_dir.is_dir():
        raise typer.BadParameter(f"Image source directory does not exist: {source_dir}")

    image_index = build_timestamped_image_index(
        source_dir,
        sample_frequency=image_cfg.get("sample_frequency"),
    )
    index_path = config.raw["paths"].get("image_index_path")
    index_target: Path | None = None
    index_partial: Path | None = None
    output_path = config.raw["paths"]["image_feature_path"]
    with image_feature_cache_lock(output_path):
        if index_path:
            index_target = Path(index_path)
            index_target.parent.mkdir(parents=True, exist_ok=True)
            index_partial = index_target.with_suffix(f"{index_target.suffix}.partial")
            image_index.to_csv(index_partial, index=False)
        if not force and Path(output_path).exists():
            validate_image_feature_cache(output_path, image_index, config.raw)
            feature_rows = len(pd.read_csv(output_path))
            if index_target is not None and index_partial is not None:
                index_partial.replace(index_target)
        else:
            feature_rows = stream_physical_image_features(
                config.raw,
                image_index=image_index,
                output_path=output_path,
                acquire_lock=False,
                index_path=index_target,
                index_partial=index_partial,
            )
    console.print(
        {
            "site": config.site_name,
            "source_images": len(image_index),
            "duplicate_timestamps": int(image_index["duplicate_count"].sum()),
            "feature_rows": feature_rows,
            "index_path": index_path,
            "feature_path": output_path,
        }
    )


@app.command("inspect-fisheye")
def inspect_fisheye(
    config_path: Path = typer.Argument(..., help="YAML dataset-build config path."),
    source_image: Path = typer.Argument(..., help="Explicit source image path."),
    output_dir: Path = typer.Argument(..., help="Explicit candidate directory for inspection artifacts."),
) -> None:
    """Write one read-only fisheye inspection bundle outside formal artifacts."""
    try:
        candidate_dir = _fisheye_inspection_output_dir(output_dir)
        config = DatasetBuildConfig.from_yaml(config_path)
        metadata = inspect_fisheye_image(
            data_cfg=config.raw,
            source_image=source_image,
            output_dir=candidate_dir,
            build_config_path=config_path,
        )
    except (FileNotFoundError, KeyError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    console.print(
        {
            "source_image": metadata["source_image"]["path"],
            "output_dir": metadata["outputs"]["directory"],
            "metadata": metadata["outputs"]["metadata"],
        }
    )


@app.command("build-dataset")
def build_dataset(
    config_path: Path = typer.Argument(..., help="YAML dataset-build config path."),
    scale: Optional[str] = typer.Option(
        None,
        "--scale",
        help="Override project.scale: single_point | ultra_short | day_ahead | medium_term | short_term.",
    ),
) -> None:
    """Build a Feature CSV from raw PV + weather (+ optional sky images)."""

    config = DatasetBuildConfig.from_yaml(config_path, scale_name=scale)
    if config.scale_name in {"single_point", "ultra_short"}:
        outputs = build_ultra_short_dataset(config.raw)
    else:
        outputs = build_day_ahead_dataset(config.raw)

    table = Table(title=f"Dataset Build — {config.site_name} / {config.scale_name}")
    table.add_column("Key")
    table.add_column("Value", justify="right")
    for key, value in outputs.items():
        table.add_row(key, str(value))
    console.print(table)


@app.command("ingest")
def ingest(
    config_path: Path = typer.Argument(..., help="YAML ingest config path (e.g. configs/ingest/hangyan.yaml)."),
    batch: Optional[Path] = typer.Option(None, "--batch", help="Specific batch directory or zip to process."),
) -> None:
    """Ingest raw data into standardised CSVs (Stage 1 only)."""

    cfg = load_ingest_config(config_path)
    result = run_ingest(cfg, batch_path=batch)

    table = Table(title=f"Ingest — {cfg['project']['site']}")
    table.add_column("Step")
    table.add_column("Key")
    table.add_column("Value", justify="right")
    for step_name, step_data in result.items():
        if isinstance(step_data, dict):
            for k, v in step_data.items():
                if k != "path":
                    table.add_row(step_name, k, str(v))
    console.print(table)


@app.command("pipeline")
def pipeline(
    config_path: Path = typer.Argument(..., help="YAML ingest config path."),
    batch: Optional[Path] = typer.Option(None, "--batch", help="Specific batch directory to process."),
    build_configs: Optional[list[Path]] = typer.Option(None, "--build-config", help="Dataset build config(s) to run after ingest."),
) -> None:
    """Run the full data pipeline: Ingest → Build."""

    result = run_pipeline(
        config_path,
        batch_path=batch,
        build_config_paths=build_configs,
    )

    table = Table(title="Pipeline Results")
    table.add_column("Stage")
    table.add_column("Key")
    table.add_column("Value", justify="right")

    for step_name, step_data in result.get("ingest", {}).items():
        if isinstance(step_data, dict):
            for k, v in step_data.items():
                if k != "path":
                    table.add_row(f"ingest.{step_name}", k, str(v))

    for build in result.get("build", []):
        name = build.get("name", "?")
        for k, v in build.items():
            if k != "name":
                table.add_row(f"build.{name}", k, str(v))

    console.print(table)


def main() -> None:
    app()
