"""Pipeline orchestration for PV forecasting."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from solar_power_forecast.configs import PipelineConfig
from solar_power_forecast.data.data_schema import PVForecastDataset
from solar_power_forecast.evaluation import evaluate_forecast_frame
from solar_power_forecast.inference.model_manifest import build_model_manifest, save_model_manifest
from solar_power_forecast.models import build_model
from solar_power_forecast.pipeline.pipeline_output import save_forecast_csv, save_forecast_parquet
from solar_power_forecast.pipeline.pipeline_result import PipelineRunResult
from solar_power_forecast.pipeline.pipeline_splitting import split_feature_dataset

logger = logging.getLogger(__name__)


class PVForecastPipeline:
    """Orchestrate one configured PV forecast scale."""

    def __init__(self, config: PipelineConfig):
        self.config = config

    def run(self) -> PipelineRunResult:
        output_dir = self._output_dir()
        log_state = self._attach_train_log(output_dir)
        try:
            logger.info(
                "Starting PV pipeline site=%s scale=%s model=%s dataset=%s output_dir=%s",
                self.config.site_name,
                self.config.scale.name,
                self.config.model.name,
                self.config.data.path,
                output_dir,
            )
            dataset = self._load_dataset()
            train, val, test = split_feature_dataset(dataset, self.config)
            if len(train) == 0:
                raise ValueError("Configured dataset has no train rows")
            if len(test) == 0:
                raise ValueError("Configured dataset has no test rows")

            forecaster = build_model(self.config)
            forecaster.fit(train, val if len(val) > 0 else None)
            forecast_frame = forecaster.predict(test)
            forecast = self._postprocess(forecast_frame.frame)

            model_paths = forecaster.save(output_dir)
            metrics = self._metrics(forecast)
            saved = self._save_run_outputs(output_dir, forecast, metrics)
            manifest = build_model_manifest(
                self.config,
                required_feature_columns=forecaster.required_feature_columns(),
                model_files={
                    key: str(path.relative_to(output_dir / "model"))
                    for key, path in model_paths.items()
                },
                interval_offsets=forecaster.interval_offsets,
            )
            manifest_path = save_model_manifest(manifest, output_dir / "model")
            primary_model_path = model_paths.get("model") or next(iter(model_paths.values()), None)
            return PipelineRunResult(
                site_name=self.config.site_name,
                scale_name=self.config.scale.name,
                forecast=forecast,
                metrics=metrics,
                train_data=train.frame,
                test_data=test.frame,
                output_dir=output_dir,
                model_path=primary_model_path,
                manifest_path=manifest_path,
                forecast_csv_path=saved["forecast_csv_path"],
                forecast_parquet_path=saved["forecast_parquet_path"],
                metrics_path=saved["metrics_path"],
                feature_importance_path=saved.get("feature_importance_path"),
            )
        finally:
            self._detach_train_log(log_state)

    def _load_dataset(self) -> PVForecastDataset:
        dataset_path = Path(self.config.data.path)
        if not dataset_path.exists():
            raise FileNotFoundError(
                f"Feature dataset does not exist: {dataset_path}. "
                "PVForecastPipeline does not auto-build feature datasets."
            )
        frame = pd.read_csv(dataset_path)
        dataset = PVForecastDataset(frame=frame)
        horizons = {int(h) for h in self.config.scale.horizon_minutes}
        dataset = dataset.filter_horizons(horizons)
        if self.config.data.issue_hours_local:
            dataset = dataset.filter_issue_hours(self.config.data.issue_hours_local)
        return dataset

    def _metrics(self, forecast: pd.DataFrame) -> dict[str, object]:
        model_metrics = evaluate_forecast_frame(
            forecast,
            capacity_kw=self.config.data.capacity_kw,
            prediction_col="pred_power",
            generation_only=self.config.evaluation.generation_only_metrics,
        )
        baseline_metrics = evaluate_forecast_frame(
            forecast,
            capacity_kw=self.config.data.capacity_kw,
            prediction_col="baseline_smart_persistence",
            generation_only=self.config.evaluation.generation_only_metrics,
        )
        metrics = {
            "site": self.config.site_name,
            "scale": self.config.scale.name,
            "architecture": self.config.model.architecture,
            "model": model_metrics,
            "smart_persistence": baseline_metrics,
            "n_rows": int(len(forecast)),
        }
        return self._json_safe(metrics)

    def _save_run_outputs(
        self,
        output_dir: Path,
        forecast: pd.DataFrame,
        metrics: dict[str, object],
    ) -> dict[str, Path | None]:
        paths: dict[str, Path | None] = {
            "forecast_csv_path": None,
            "forecast_parquet_path": None,
            "metrics_path": None,
            "feature_importance_path": output_dir / "artifacts" / self.config.output.feature_importance_filename,
        }
        if self.config.output.save_artifacts:
            paths["forecast_csv_path"] = output_dir / "artifacts" / self.config.output.forecast_filename
            paths["forecast_parquet_path"] = output_dir / "artifacts" / self.config.output.forecast_parquet_filename
            save_forecast_csv(forecast, paths["forecast_csv_path"])
            save_forecast_parquet(forecast, paths["forecast_parquet_path"])
        if self.config.output.save_metrics:
            metrics_path = output_dir / "artifacts" / self.config.output.metrics_filename
            metrics_path.write_text(
                json.dumps(self._json_safe(metrics), ensure_ascii=False, indent=2, allow_nan=False),
                encoding="utf-8",
            )
            paths["metrics_path"] = metrics_path
        return paths

    def _output_dir(self) -> Path:
        output = Path(self.config.output.root_dir) / self.config.model.name / self.config.scale.name / self.config.site_name
        (output / "model").mkdir(parents=True, exist_ok=True)
        (output / "artifacts").mkdir(parents=True, exist_ok=True)
        (output / "logs").mkdir(parents=True, exist_ok=True)
        return output

    def _attach_train_log(self, output_dir: Path) -> tuple[logging.Handler, int, int]:
        log_path = output_dir / "logs" / self.config.output.train_log_filename
        root_logger = logging.getLogger()
        package_logger = logging.getLogger("solar_power_forecast")
        previous_root_level = root_logger.level
        previous_package_level = package_logger.level
        if root_logger.level > logging.INFO:
            root_logger.setLevel(logging.INFO)
        if package_logger.level > logging.INFO or package_logger.level == logging.NOTSET:
            package_logger.setLevel(logging.INFO)
        handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
        handler.setLevel(logging.INFO)
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s:%(name)s:%(message)s"))
        root_logger.addHandler(handler)
        logger.info("Writing pipeline train log to %s", log_path)
        return handler, previous_root_level, previous_package_level

    def _detach_train_log(self, log_state: tuple[logging.Handler, int, int] | None) -> None:
        if log_state is None:
            return
        handler, previous_root_level, previous_package_level = log_state
        root_logger = logging.getLogger()
        package_logger = logging.getLogger("solar_power_forecast")
        root_logger.removeHandler(handler)
        root_logger.setLevel(previous_root_level)
        package_logger.setLevel(previous_package_level)
        handler.close()

    def _postprocess(self, forecast: pd.DataFrame) -> pd.DataFrame:
        if not self.config.postprocess.clip_negative:
            return forecast
        out = forecast.copy()
        for col in ("pred_power", "pred_p10", "pred_p90"):
            if col in out.columns:
                out[col] = out[col].clip(lower=0.0)
        return out

    def _json_safe(self, value: Any) -> Any:
        if isinstance(value, dict):
            return {key: self._json_safe(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self._json_safe(item) for item in value]
        if isinstance(value, tuple):
            return [self._json_safe(item) for item in value]
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            value = float(value)
        if isinstance(value, float):
            return value if np.isfinite(value) else None
        return value
