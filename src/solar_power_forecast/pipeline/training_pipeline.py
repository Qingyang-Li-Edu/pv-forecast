"""Single-package training pipeline for the PV forecasting project."""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from solar_power_forecast.configs import PipelineConfig
from solar_power_forecast.evaluation import (
    audit_medium_term_coverage,
    evaluate_training_records,
    normalise_prediction_records,
)
from solar_power_forecast.inference.model_package_manifest import build_model_manifest, save_model_manifest
from solar_power_forecast.models.lightgbm_training import PVLightGBMForecaster


logger = logging.getLogger(__name__)

_DATASET_REQUIRED_COLUMNS = {
    "split",
    "issue_time",
    "target_time",
    "horizon_min",
    "target",
    "csi_target",
    "csi_issue",
    "p_clear_target",
    "is_generation_time",
}
_DATASET_PROVENANCE_COLUMNS = {
    "is_interpolated_issue",
    "is_interpolated_target",
}


@dataclass(frozen=True)
class PipelineRunResult:
    site_name: str
    scale_name: str
    run_id: str
    metrics: dict[str, Any]
    output_dir: Path
    summary: dict[str, Any] = field(default_factory=dict)
    model_path: Path | None = None
    manifest_path: Path | None = None
    prediction_records_csv_path: Path | None = None
    prediction_records_parquet_path: Path | None = None
    metrics_path: Path | None = None
    training_summary_path: Path | None = None
    feature_importance_path: Path | None = None


class PVForecastPipeline:
    """Load one configured dataset, train one package, and write compact artifacts."""

    def __init__(self, config: PipelineConfig):
        self.config = config

    def run(self) -> PipelineRunResult:
        working_dir = self._prepare_output_dir()
        log_state: tuple[logging.Handler, int, int] | None = None
        try:
            log_state = self._attach_train_log(working_dir)
            dataset = self._load_dataset()
            dataset_path = Path(self.config.data.path)
            dataset_manifest_path = self._dataset_manifest_path(dataset_path)
            test_target_dates = self._validate_dataset_test_window(
                dataset,
                dataset_path=dataset_path,
                dataset_manifest_path=dataset_manifest_path,
            )
            medium_term_coverage_audit = self._audit_medium_term_coverage(
                dataset,
                test_target_dates=test_target_dates,
            )
            split_counts = {str(key): int(value) for key, value in dataset["split"].value_counts().items()}
            train, validation, test = self._split_dataset(dataset)
            del dataset
            if train.empty:
                raise ValueError("Configured dataset has no train rows")
            if test.empty:
                raise ValueError("Configured dataset has no test rows")

            forecaster = PVLightGBMForecaster(self.config)
            forecaster.fit(train, validation)
            del train, validation
            forecast = forecaster.predict(test)
            del test
            self._drop_unused_forecast_columns(forecast)

            model_paths = forecaster.save(working_dir)
            manifest = build_model_manifest(
                self.config,
                required_feature_columns=forecaster.required_feature_columns(),
                model_files={
                    key: str(path.relative_to(working_dir / "model"))
                    for key, path in model_paths.items()
                },
                scaler_files={
                    key: str(path.relative_to(working_dir / "model"))
                    for key, path in getattr(forecaster, "scaler_files", {}).items()
                },
                fallback_routes=dict(getattr(forecaster, "fallback_routes", {})),
                run_id=self.config.output.run_id,
                dataset_sha256=self._sha256(dataset_path),
                dataset_manifest_sha256=(
                    self._sha256(dataset_manifest_path) if dataset_manifest_path is not None else ""
                ),
                config_sha256=self._config_sha256(),
                split_counts=split_counts,
                test_target_dates=list(test_target_dates),
                interval_calibration=forecaster.interval_calibration,
            )
            manifest_path = save_model_manifest(manifest, working_dir / "model")
            records = normalise_prediction_records(
                forecast,
                site=self.config.site_name,
                scale=self.config.scale.name,
                run_id=self.config.output.run_id,
                timezone=self.config.data.timezone,
                capacity_kw=self.config.data.capacity_kw,
                dataset_sha256=manifest.dataset_sha256,
                dataset_manifest_sha256=manifest.dataset_manifest_sha256,
                model_manifest_sha256=self._sha256(manifest_path),
            )
            del forecast
            metrics = evaluate_training_records(
                records,
                scale=self.config.scale.name,
                capacity_kw=self.config.data.capacity_kw,
                issue_hours_local=self.config.data.issue_hours_local or None,
                expected_target_dates=(
                    test_target_dates
                    if self.config.scale.name == "medium_term"
                    else None
                ),
            )
            if medium_term_coverage_audit is not None:
                metrics["medium_term_coverage_audit"] = medium_term_coverage_audit
            saved = self._save_run_outputs(working_dir, records, metrics)
            primary_model_path = (
                model_paths.get("point")
                or model_paths.get("model")
                or next(iter(model_paths.values()), None)
            )
            relative_paths = {
                "model": primary_model_path.relative_to(working_dir) if primary_model_path else None,
                "manifest": manifest_path.relative_to(working_dir),
                "records_csv": saved["prediction_records_csv_path"].relative_to(working_dir),
                "records_parquet": saved["prediction_records_parquet_path"].relative_to(working_dir),
                "metrics": saved["metrics_path"].relative_to(working_dir),
            }
            self._detach_train_log(log_state)
            log_state = None
            output_dir = self._publish_output_dir(working_dir)
            return PipelineRunResult(
                site_name=self.config.site_name,
                scale_name=self.config.scale.name,
                run_id=self.config.output.run_id,
                metrics=metrics,
                output_dir=output_dir,
                summary={
                    "prediction_rows": int(len(records)),
                    "split_counts": split_counts,
                },
                model_path=(
                    output_dir / relative_paths["model"]
                    if relative_paths["model"] is not None
                    else None
                ),
                manifest_path=output_dir / relative_paths["manifest"],
                prediction_records_csv_path=output_dir / relative_paths["records_csv"],
                prediction_records_parquet_path=output_dir / relative_paths["records_parquet"],
                metrics_path=output_dir / relative_paths["metrics"],
                training_summary_path=output_dir / "artifacts" / "training_summary.json",
                feature_importance_path=(
                    output_dir / "artifacts" / self.config.output.feature_importance_filename
                ),
            )
        except BaseException:
            try:
                if log_state is not None:
                    self._detach_train_log(log_state)
            finally:
                self._cleanup_output_dir(working_dir)
            raise

    def _load_dataset(self) -> pd.DataFrame:
        dataset_path = Path(self.config.data.path)
        if not dataset_path.exists():
            raise FileNotFoundError(f"Training dataset does not exist: {dataset_path}")
        available = set(pd.read_csv(dataset_path, nrows=0).columns)
        selected = (
            _DATASET_REQUIRED_COLUMNS
            | set(self.config.model.features)
            | (_DATASET_PROVENANCE_COLUMNS & available)
        )
        missing = sorted(selected - available)
        if missing:
            raise KeyError(f"Training dataset is missing required columns: {missing}")
        numeric_columns = selected - {
            "split",
            "issue_time",
            "target_time",
            "horizon_min",
            "is_generation_time",
            *_DATASET_PROVENANCE_COLUMNS,
        }
        dtypes = {column: "float32" for column in numeric_columns}
        dtypes.update(
            {
                "horizon_min": "int32",
                "is_generation_time": "bool",
                "split": "category",
            }
        )
        for column in _DATASET_PROVENANCE_COLUMNS & selected:
            dtypes[column] = "int8"
        frame = pd.read_csv(
            dataset_path,
            usecols=sorted(selected),
            parse_dates=["issue_time", "target_time"],
            dtype=dtypes,
        )
        selected_rows = frame["horizon_min"].isin(self.config.scale.horizon_minutes)
        if self.config.data.issue_hours_local:
            selected_rows &= frame["issue_time"].dt.hour.isin(self.config.data.issue_hours_local)
        if not selected_rows.all():
            frame = frame.loc[selected_rows].copy()
        return frame

    def _split_dataset(self, frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        evaluation = self.config.evaluation
        return (
            frame.loc[frame["split"].isin(evaluation.train_splits)],
            frame.loc[frame["split"].isin(evaluation.validation_splits)],
            frame.loc[frame["split"].isin(evaluation.test_splits)],
        )

    def _prepare_output_dir(self) -> Path:
        output_dir = self._output_dir()
        if output_dir.exists():
            raise FileExistsError(
                f"Candidate package already exists and will not be overwritten: {output_dir}. "
                "Set a new output.run_id for a new training run."
            )
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        working_dir = Path(
            tempfile.mkdtemp(prefix=f".{output_dir.name}.tmp-", dir=output_dir.parent)
        )
        try:
            for name in ("model", "artifacts", "logs"):
                (working_dir / name).mkdir()
        except BaseException:
            self._cleanup_output_dir(working_dir)
            raise
        return working_dir

    def _publish_output_dir(self, working_dir: Path) -> Path:
        output_dir = self._output_dir()
        if output_dir.exists():
            raise FileExistsError(
                f"Candidate package already exists and will not be overwritten: {output_dir}. "
                "Set a new output.run_id for a new training run."
            )
        working_dir.rename(output_dir)
        return output_dir

    @staticmethod
    def _cleanup_output_dir(working_dir: Path) -> None:
        shutil.rmtree(working_dir, ignore_errors=True)

    def _output_dir(self) -> Path:
        root = Path(self.config.output.root_dir)
        if self.config.output.run_id:
            root = root / "candidates" / self.config.output.run_id
        return root / self.config.model.name / self.config.scale.name / self.config.site_name

    def _save_run_outputs(
        self,
        output_dir: Path,
        records: pd.DataFrame,
        metrics: dict[str, Any],
    ) -> dict[str, Path]:
        artifacts = output_dir / "artifacts"
        records_csv = artifacts / "prediction_records.csv"
        records_parquet = artifacts / "prediction_records.parquet"
        metrics_path = artifacts / self.config.output.metrics_filename
        records.to_csv(records_csv, index=False)
        records.to_parquet(records_parquet, index=False)
        metrics_path.write_text(
            json.dumps(self._json_safe(metrics), ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8",
        )
        return {
            "prediction_records_csv_path": records_csv,
            "prediction_records_parquet_path": records_parquet,
            "metrics_path": metrics_path,
        }

    @staticmethod
    def _drop_unused_forecast_columns(frame: pd.DataFrame) -> None:
        keep = {
            "issue_time",
            "target_time",
            "horizon_min",
            "target",
            "pred_power",
            "pred_p10",
            "pred_p90",
            "is_generation_time",
            "split",
            "single_point_route",
            "model_group",
            "is_interpolated_issue",
            "is_interpolated_target",
        }
        drop = [column for column in frame.columns if column not in keep]
        if drop:
            frame.drop(columns=drop, inplace=True)

    def _dataset_manifest_path(self, dataset_path: Path) -> Path | None:
        configured = (self.config.raw.get("data") or {}).get("dataset_manifest_path")
        if configured:
            path = Path(str(configured))
            return path if path.exists() else None
        try:
            project_root = dataset_path.parents[3]
        except IndexError:
            return None
        candidate = project_root / "outputs" / "dataset_build" / self.config.site_name / self.config.scale.name / "manifest.json"
        return candidate if candidate.exists() else None

    @staticmethod
    def _is_managed_dataset_path(dataset_path: Path) -> bool:
        return dataset_path.parent.name == "dataset" and dataset_path.parent.parent.name != ""

    def _validate_dataset_test_window(
        self,
        dataset: pd.DataFrame,
        *,
        dataset_path: Path,
        dataset_manifest_path: Path | None,
    ) -> tuple[str, ...]:
        """Verify the CSV test partition against its build-time date contract before fitting."""
        managed = self._is_managed_dataset_path(dataset_path)
        if dataset_manifest_path is None:
            if managed:
                raise FileNotFoundError(
                    f"Managed dataset is missing its build manifest: {dataset_path}"
                )
            return ()
        try:
            payload = json.loads(dataset_manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"Could not read dataset manifest {dataset_manifest_path}: {exc}"
            ) from exc
        configured = payload.get("configured_test_dates")
        actual = payload.get("actual_test_target_dates")
        missing = payload.get("missing_test_target_dates")
        unexpected = payload.get("unexpected_test_target_dates")
        if not all(isinstance(values, list) for values in (configured, actual, missing, unexpected)):
            if managed:
                raise ValueError(
                    "Managed dataset manifest is missing the test-date contract: "
                    f"{dataset_manifest_path}"
                )
            return ()
        if not all(isinstance(value, str) for values in (configured, actual, missing, unexpected) for value in values):
            raise ValueError(f"Dataset manifest test-date contract has non-string values: {dataset_manifest_path}")
        if missing or unexpected or configured != actual:
            raise ValueError(
                "Dataset manifest test-date contract is not exact: "
                f"missing={missing}, unexpected={unexpected}, configured={configured}, actual={actual}"
            )
        if managed and len(configured) != 21:
            raise ValueError(
                f"Managed dataset requires exactly 21 test dates; got {len(configured)} in {dataset_manifest_path}"
            )
        dataset_test_dates = sorted(
            pd.to_datetime(dataset.loc[dataset["split"] == "test", "target_time"], errors="raise")
            .dt.normalize()
            .dt.strftime("%Y-%m-%d")
            .unique()
            .tolist()
        )
        if dataset_test_dates != configured:
            raise ValueError(
                "Dataset CSV test dates do not match its manifest: "
                f"csv={dataset_test_dates}, manifest={configured}"
            )
        return tuple(configured)

    def _audit_medium_term_coverage(
        self,
        dataset: pd.DataFrame,
        *,
        test_target_dates: tuple[str, ...],
    ) -> dict[str, Any] | None:
        if self.config.scale.name != "medium_term":
            return None
        test_rows = dataset.loc[dataset["split"].isin(self.config.evaluation.test_splits)]
        audit = audit_medium_term_coverage(
            test_rows,
            expected_target_dates=test_target_dates,
            timezone=self.config.data.timezone,
            issue_hours_local=self.config.data.issue_hours_local or None,
        )
        if not audit["complete"]:
            logger.warning(
                "%s medium-term coverage audit incomplete (expected 10-day horizon cap "
                "vs actual 10.67-day model horizon); training continues: "
                "%s/%s complete days, %s/%s complete curves",
                self.config.site_name.capitalize(),
                audit["complete_target_day_count"],
                audit["expected_target_day_count"],
                audit["complete_batch_count"],
                audit["expected_batch_count"],
            )
        return audit

    def _config_sha256(self) -> str:
        raw = json.dumps(self.config.raw, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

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
        return handler, previous_root_level, previous_package_level

    @staticmethod
    def _detach_train_log(log_state: tuple[logging.Handler, int, int]) -> None:
        handler, previous_root_level, previous_package_level = log_state
        root_logger = logging.getLogger()
        package_logger = logging.getLogger("solar_power_forecast")
        root_logger.removeHandler(handler)
        root_logger.setLevel(previous_root_level)
        package_logger.setLevel(previous_package_level)
        handler.close()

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
