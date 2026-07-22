"""Run multiple PV forecast configs."""

from __future__ import annotations

from pathlib import Path

from solar_power_forecast.configs import PipelineConfig
from solar_power_forecast.pipeline.forecast_pipeline import PVForecastPipeline
from solar_power_forecast.pipeline.pipeline_result import PipelineRunResult


class MultiScaleForecastRunner:
    def __init__(self, config_paths: list[str | Path]):
        self.config_paths = [Path(path) for path in config_paths]

    def run(self) -> dict[str, PipelineRunResult]:
        results: dict[str, PipelineRunResult] = {}
        for path in self.config_paths:
            config = PipelineConfig.from_yaml(path)
            result = PVForecastPipeline(config).run()
            key = f"{result.site_name}_{result.scale_name}"
            results[key] = result
        return results
