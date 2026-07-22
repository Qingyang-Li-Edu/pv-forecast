"""Command-line entry points for PV forecasting."""

from __future__ import annotations

import logging
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from solar_power_forecast.configs import DatasetBuildConfig, PipelineConfig
from solar_power_forecast.data import (
    build_day_ahead_dataset,
    build_ultra_short_dataset,
    fetch_open_meteo_archive,
)
from solar_power_forecast.pipeline.forecast_pipeline import PVForecastPipeline
from solar_power_forecast.pipeline.multi_scale_runner import MultiScaleForecastRunner

app = typer.Typer(help="Multi-scale PV power forecasting CLI.")
console = Console()
logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")


@app.command("run-config")
def run_config(
    config_path: Path = typer.Argument(..., help="YAML pipeline config path."),
) -> None:
    """Train and evaluate a single scale from a YAML PipelineConfig."""

    config = PipelineConfig.from_yaml(config_path)
    result = PVForecastPipeline(config).run()

    table = Table(title=f"PV Forecast — {config.site_name} / {config.scale_name}")
    table.add_column("Key")
    table.add_column("Value", justify="right")
    metrics = result.metrics or {}
    for section in ("model", "smart_persistence"):
        for key, value in (metrics.get(section) or {}).items():
            table.add_row(f"{section}.{key}", f"{value:.6f}" if isinstance(value, float) else str(value))
    table.add_row("baf", str(metrics.get("baf", "")))
    table.add_row("mha", str(metrics.get("mha", "")))
    table.add_row("n_rows", str(metrics.get("n_rows", "")))
    if result.forecast_csv_path:
        table.add_row("forecast_csv", str(result.forecast_csv_path))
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
    table.add_column("MAE", justify="right")
    table.add_column("RMSE", justify="right")
    table.add_column("MAPE", justify="right")
    table.add_column("BAF", justify="right")
    table.add_column("MHA", justify="right")
    for key, result in results.items():
        metrics = result.metrics or {}
        model_m = metrics.get("model") or {}
        table.add_row(
            key,
            f"{model_m.get('mae', 0):.4f}",
            f"{model_m.get('rmse', 0):.4f}",
            f"{model_m.get('mape', 0):.4f}",
            str(metrics.get("baf", "")),
            str(metrics.get("mha", "")),
        )
    console.print(table)


@app.command("fetch-weather")
def fetch_weather(
    config_path: Path = typer.Argument(..., help="YAML dataset-build config path."),
) -> None:
    """Fetch historical weather from Open-Meteo for a dataset-build config's site."""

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
    )
    table = Table(title=f"Open-Meteo Weather Fetch — {config.site_name}")
    table.add_column("Key")
    table.add_column("Value", justify="right")
    for key, value in summary.items():
        table.add_row(key, str(value))
    console.print(table)


@app.command("build-dataset")
def build_dataset(
    config_path: Path = typer.Argument(..., help="YAML dataset-build config path."),
    scale: str = typer.Option(
        ...,
        "--scale",
        help="single_point | ultra_short | day_ahead | medium_term | short_term",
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


def main() -> None:
    app()
