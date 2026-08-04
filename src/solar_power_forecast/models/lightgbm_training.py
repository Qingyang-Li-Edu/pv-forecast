"""LightGBM models used by the five PV forecasting scales."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from solar_power_forecast.configs import PipelineConfig
from solar_power_forecast.evaluation import rmse
from solar_power_forecast.features import FeatureScaler


_CORE_TRAINING_COLUMNS = (
    "target",
    "csi_target",
    "csi_issue",
    "p_clear_target",
    "is_generation_time",
)


@dataclass
class PVGroupModel:
    """A single CSI-target LightGBM head and its feature contract."""

    name: str
    features: list[str]
    model: LGBMRegressor
    target_type: str
    best_iteration: int | None = None

    def predict_power(self, frame: pd.DataFrame, *, capacity_kw: float, pred_csi_clip_max: float) -> np.ndarray:
        raw_prediction = self.model.predict(frame[self.features])
        if self.target_type == "residual":
            csi_prediction = frame["csi_issue"].to_numpy(dtype=np.float64) + raw_prediction
        elif self.target_type == "direct_csi":
            csi_prediction = raw_prediction
        else:
            raise ValueError(f"Unsupported target_type: {self.target_type}")
        csi_prediction = np.clip(csi_prediction, 0.0, pred_csi_clip_max)
        return np.clip(
            csi_prediction * frame["p_clear_target"].to_numpy(dtype=np.float64),
            0.0,
            capacity_kw,
        )


def compute_target(frame: pd.DataFrame, target_type: str) -> np.ndarray:
    if target_type == "residual":
        return frame["csi_target"].to_numpy(np.float64) - frame["csi_issue"].to_numpy(np.float64)
    if target_type == "direct_csi":
        return frame["csi_target"].to_numpy(np.float64)
    raise ValueError(f"Unsupported target_type: {target_type}")


def filter_training_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Drop only rows missing PV/CSI target values; keep weather NaN for LightGBM."""
    missing = sorted(column for column in _CORE_TRAINING_COLUMNS if column not in frame.columns)
    if missing:
        raise KeyError(f"Training data missing required columns: {missing}")
    keep = frame.loc[:, _CORE_TRAINING_COLUMNS].notna().all(axis=1)
    return frame if keep.all() else frame.loc[keep]


def order_prediction_interval(
    lower: np.ndarray,
    point: np.ndarray,
    upper: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ensure P10 <= point prediction <= P90 after independent quantile fitting."""
    return (
        np.minimum(np.minimum(lower, point), upper),
        point,
        np.maximum(np.maximum(lower, point), upper),
    )


def fit_group_model(
    train_frame: pd.DataFrame,
    *,
    name: str,
    features: list[str],
    params: dict[str, Any],
    target_type: str,
    validation_frame: pd.DataFrame | None = None,
    quantile_alpha: float | None = None,
) -> PVGroupModel:
    """Fit one point or quantile CSI model, optionally with early stopping."""
    model_params = dict(params)
    evaluation_metric = "rmse"
    if quantile_alpha is not None:
        model_params.update({"objective": "quantile", "alpha": float(quantile_alpha)})
        evaluation_metric = "quantile"
    model = LGBMRegressor(**model_params)
    fit_kwargs: dict[str, Any] = {}
    if validation_frame is not None and not validation_frame.empty:
        fit_kwargs = {
            "eval_set": [
                (
                    validation_frame[features],
                    compute_target(validation_frame, target_type),
                )
            ],
            "eval_metric": evaluation_metric,
            "callbacks": [
                lgb.early_stopping(stopping_rounds=50, verbose=True),
                lgb.log_evaluation(period=100),
            ],
        }
    model.fit(train_frame[features], compute_target(train_frame, target_type), **fit_kwargs)
    return PVGroupModel(
        name=name,
        features=features,
        model=model,
        target_type=target_type,
        best_iteration=getattr(model, "best_iteration_", None),
    )


def _final_params(params: dict[str, Any], early_model: PVGroupModel) -> dict[str, Any]:
    final = dict(params)
    if early_model.best_iteration is not None:
        final["n_estimators"] = int(early_model.best_iteration)
    return final


def _fit_model_triplet(
    train_frame: pd.DataFrame,
    validation_frame: pd.DataFrame,
    *,
    name: str,
    features: list[str],
    params: dict[str, Any],
    target_type: str,
) -> tuple[dict[str, PVGroupModel], dict[str, PVGroupModel]]:
    """Select iterations on validation, then refit P10/point/P90 with train+validation."""
    if validation_frame.empty:
        raise ValueError("A non-empty validation split is required for Phase 1")
    early_models = {
        "point": fit_group_model(
            train_frame,
            name=name,
            features=features,
            params=params,
            target_type=target_type,
            validation_frame=validation_frame,
        ),
        "p10": fit_group_model(
            train_frame,
            name=f"{name}_p10",
            features=features,
            params=params,
            target_type=target_type,
            validation_frame=validation_frame,
            quantile_alpha=0.10,
        ),
        "p90": fit_group_model(
            train_frame,
            name=f"{name}_p90",
            features=features,
            params=params,
            target_type=target_type,
            validation_frame=validation_frame,
            quantile_alpha=0.90,
        ),
    }
    final_frame = pd.concat([train_frame, validation_frame], ignore_index=True)
    final_models = {
        "point": fit_group_model(
            final_frame,
            name=name,
            features=features,
            params=_final_params(params, early_models["point"]),
            target_type=target_type,
        ),
        "p10": fit_group_model(
            final_frame,
            name=f"{name}_p10",
            features=features,
            params=_final_params(params, early_models["p10"]),
            target_type=target_type,
            quantile_alpha=0.10,
        ),
        "p90": fit_group_model(
            final_frame,
            name=f"{name}_p90",
            features=features,
            params=_final_params(params, early_models["p90"]),
            target_type=target_type,
            quantile_alpha=0.90,
        ),
    }
    return final_models, early_models


class PVLightGBMForecaster:
    """Train one configured LightGBM package and emit point plus P10/P90 forecasts."""

    interval_calibration = {
        "method": "lightgbm_quantile",
        "lower_quantile": 0.10,
        "upper_quantile": 0.90,
        "fit_data": "train_and_validation_only",
    }

    def __init__(self, config: PipelineConfig):
        self.config = config
        self._features = list(config.model.features)
        self._architecture = config.model.architecture
        self._group_models: dict[str, PVGroupModel] = {}
        self._horizon_models: dict[int, dict[str, Any]] = {}
        self._scaler: FeatureScaler | None = None
        self._scaler_files: dict[str, Path] = {}
        self._importance_parts: list[pd.DataFrame] = []
        self._training_summary: dict[str, Any] = {}
        self._fitted = False

    def required_feature_columns(self) -> list[str]:
        return list(self._features)

    @property
    def scaler_files(self) -> dict[str, Path]:
        return dict(self._scaler_files)

    @property
    def fallback_routes(self) -> dict[str, str]:
        if self._architecture != "per_horizon":
            return {}
        return {
            str(horizon): (
                "smart_persistence" if artifact["use_smart_persistence"] else "lightgbm"
            )
            for horizon, artifact in self._horizon_models.items()
        }

    def fit(self, train_frame: pd.DataFrame, validation_frame: pd.DataFrame | None = None) -> "PVLightGBMForecaster":
        if validation_frame is None or validation_frame.empty:
            raise ValueError("A non-empty validation split is required for Phase 1")
        train = filter_training_rows(train_frame)
        validation = filter_training_rows(validation_frame)
        if validation.empty:
            raise ValueError("Validation split has no usable rows after required-field filtering")
        self._require_columns(train, self._features)
        self._require_columns(validation, self._features)
        if self._architecture == "multi_horizon_unified":
            self._fit_multi_horizon_unified(train, validation)
        elif self._architecture == "per_horizon":
            self._fit_per_horizon(train, validation)
        elif self._architecture == "single_model":
            self._fit_single_model(train, validation)
        else:
            raise ValueError(f"Unsupported architecture={self._architecture}")
        self._fitted = True
        return self

    def predict(self, test_frame: pd.DataFrame) -> pd.DataFrame:
        if not self._fitted:
            raise RuntimeError("Model must be fitted before predict")
        self._require_columns(test_frame, self._features)
        if self._architecture == "multi_horizon_unified":
            return self._predict_multi_horizon_unified(test_frame)
        if self._architecture == "per_horizon":
            return self._predict_per_horizon(test_frame)
        if self._architecture == "single_model":
            return self._predict_single_model(test_frame)
        raise ValueError(f"Unsupported architecture={self._architecture}")

    def save(self, output_dir: str | Path) -> dict[str, Path]:
        output_dir = Path(output_dir)
        model_dir = output_dir / "model"
        model_dir.mkdir(parents=True, exist_ok=True)
        paths: dict[str, Path] = {}
        self._scaler_files = {}
        if self._architecture in {"multi_horizon_unified", "single_model"}:
            for head, model in self._group_models.items():
                filename = f"{head}_model.joblib"
                path = model_dir / filename
                joblib.dump(model, path)
                paths[head] = path
            if self._scaler is not None and self._scaler.is_enabled:
                scaler_path = model_dir / "feature_scalers.joblib"
                self._scaler.save(scaler_path)
                self._scaler_files["features"] = scaler_path
        else:
            for horizon, artifact in self._horizon_models.items():
                for head, model in artifact["models"].items():
                    path = model_dir / f"h{horizon}_{head}_model.joblib"
                    joblib.dump(model, path)
                    paths[f"h{horizon}.{head}"] = path
        self._save_feature_importance(output_dir)
        summary_path = output_dir / "artifacts" / "training_summary.json"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(self._training_summary, ensure_ascii=False, indent=2), encoding="utf-8")
        return paths

    def _fit_multi_horizon_unified(self, train: pd.DataFrame, validation: pd.DataFrame) -> None:
        generation_train = self._generation_rows(train)
        generation_validation = self._generation_rows(validation)
        scaler = FeatureScaler.from_config(self.config)
        scaler.fit(generation_train)
        self._scaler = scaler
        train_scaled = scaler.transform(generation_train)
        validation_scaled = scaler.transform(generation_validation)
        self._group_models, early = _fit_model_triplet(
            train_scaled,
            validation_scaled,
            name=f"{self.config.site_name}_ultra_short",
            features=self._features,
            params=dict(self.config.model.params),
            target_type=self.config.model.target_type,
        )
        self._importance_parts = [
            self._importance_frame(self._group_models["point"].model, self._features, prefix="unified")
        ]
        self._training_summary = self._summary(train, validation, early)

    def _predict_multi_horizon_unified(self, test_frame: pd.DataFrame) -> pd.DataFrame:
        if self._scaler is None:
            raise RuntimeError("Missing fitted feature scaler")
        scaled = self._scaler.transform(test_frame.copy())
        gate = self._generation_gate(scaled)
        lower = np.zeros(len(scaled), dtype=np.float64)
        point = np.zeros(len(scaled), dtype=np.float64)
        upper = np.zeros(len(scaled), dtype=np.float64)
        if gate.any():
            lower[gate], point[gate], upper[gate] = self._predict_triplet(scaled.loc[gate], self._group_models)
        forecast = test_frame.copy().reset_index(drop=True)
        forecast["pred_p10"] = lower
        forecast["pred_power"] = point
        forecast["pred_p90"] = upper
        forecast["gate_pass"] = gate
        forecast["baseline_smart_persistence"] = np.where(gate, self._smart_persistence(forecast), 0.0)
        forecast["model_group"] = "unified"
        return forecast

    def _fit_per_horizon(self, train: pd.DataFrame, validation: pd.DataFrame) -> None:
        generation_train = self._generation_rows(train)
        generation_validation = self._generation_rows(validation)
        self._horizon_models = {}
        self._importance_parts = []
        best_iterations: dict[str, dict[str, int | None]] = {}
        for horizon in self.config.scale.horizon_minutes:
            horizon_train = generation_train.loc[generation_train["horizon_min"] == horizon]
            horizon_validation = generation_validation.loc[generation_validation["horizon_min"] == horizon]
            if horizon_train.empty:
                raise ValueError(f"No generation-time training rows for horizon={horizon}")
            if horizon_validation.empty:
                raise ValueError(f"No generation-time validation rows for horizon={horizon}")
            models, early = _fit_model_triplet(
                horizon_train,
                horizon_validation,
                name=f"{self.config.site_name}_h{int(horizon)}",
                features=self._features,
                params=dict(self.config.model.params),
                target_type=self.config.model.target_type,
            )
            use_smart_persistence = False
            if not horizon_validation.empty:
                _, validation_point, _ = self._predict_triplet(horizon_validation, early)
                use_smart_persistence = rmse(
                    horizon_validation["target"].to_numpy(float), validation_point
                ) > rmse(
                    horizon_validation["target"].to_numpy(float), self._smart_persistence(horizon_validation)
                )
            self._horizon_models[int(horizon)] = {
                "models": models,
                "features": self._features,
                "use_smart_persistence": use_smart_persistence,
            }
            self._importance_parts.append(
                self._importance_frame(models["point"].model, self._features, prefix=f"h{int(horizon)}")
            )
            best_iterations[str(int(horizon))] = {
                head: model.best_iteration for head, model in early.items()
            }
        self._training_summary = {
            "train_rows": int(len(train)),
            "validation_rows": int(len(validation)),
            "phase_2": "train_plus_validation_refit",
            "best_iterations": best_iterations,
            "interval_calibration": self.interval_calibration,
        }

    def _predict_per_horizon(self, test_frame: pd.DataFrame) -> pd.DataFrame:
        parts: list[pd.DataFrame] = []
        for horizon in self.config.scale.horizon_minutes:
            artifact = self._horizon_models[int(horizon)]
            part = test_frame.loc[test_frame["horizon_min"] == horizon].copy()
            lower, point, upper = self._predict_triplet(part, artifact["models"])
            smart_persistence = self._smart_persistence(part)
            if artifact["use_smart_persistence"]:
                point = smart_persistence
                lower, point, upper = order_prediction_interval(lower, point, upper)
            part["pred_p10"] = lower
            part["pred_power"] = point
            part["pred_p90"] = upper
            part["baseline_smart_persistence"] = smart_persistence
            part["single_point_route"] = (
                "smart_persistence_fallback" if artifact["use_smart_persistence"] else "lightgbm"
            )
            part["gate_pass"] = part["is_generation_time"].astype(bool)
            part["model_group"] = f"h{int(horizon)}"
            parts.append(part)
        return pd.concat(parts, ignore_index=True)

    def _fit_single_model(self, train: pd.DataFrame, validation: pd.DataFrame) -> None:
        generation_train = self._generation_rows(train)
        generation_validation = self._generation_rows(validation)
        self._group_models, early = _fit_model_triplet(
            generation_train,
            generation_validation,
            name=f"{self.config.site_name}_{self.config.scale.name}",
            features=self._features,
            params=dict(self.config.model.params),
            target_type=self.config.model.target_type,
        )
        self._importance_parts = [
            self._importance_frame(self._group_models["point"].model, self._features, prefix="single_model")
        ]
        self._training_summary = self._summary(train, validation, early)

    def _predict_single_model(self, test_frame: pd.DataFrame) -> pd.DataFrame:
        forecast = test_frame.copy().reset_index(drop=True)
        lower, point, upper = self._predict_triplet(forecast, self._group_models)
        forecast["pred_p10"] = lower
        forecast["pred_power"] = point
        forecast["pred_p90"] = upper
        forecast["baseline_smart_persistence"] = self._smart_persistence(forecast)
        forecast["gate_pass"] = forecast["is_generation_time"].astype(bool)
        forecast["model_group"] = "single_model"
        return forecast

    def _predict_triplet(
        self,
        frame: pd.DataFrame,
        models: dict[str, PVGroupModel],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        kwargs = {
            "capacity_kw": self.config.data.capacity_kw,
            "pred_csi_clip_max": self.config.data.pred_csi_clip_max,
        }
        lower = models["p10"].predict_power(frame, **kwargs)
        point = models["point"].predict_power(frame, **kwargs)
        upper = models["p90"].predict_power(frame, **kwargs)
        return order_prediction_interval(lower, point, upper)

    def _generation_rows(self, frame: pd.DataFrame) -> pd.DataFrame:
        if frame.empty:
            return frame
        generation_mask = frame["is_generation_time"].astype(bool)
        if not generation_mask.any():
            raise ValueError("Training split has no generation-time rows")
        return frame if generation_mask.all() else frame.loc[generation_mask]

    def _generation_gate(self, frame: pd.DataFrame) -> np.ndarray:
        return frame["p_clear_target"].to_numpy(float) > float(self.config.data.gate_threshold_kw)

    def _smart_persistence(self, frame: pd.DataFrame) -> np.ndarray:
        return np.clip(
            frame["csi_issue"].to_numpy(float) * frame["p_clear_target"].to_numpy(float),
            0.0,
            self.config.data.capacity_kw,
        )

    def _summary(
        self,
        train: pd.DataFrame,
        validation: pd.DataFrame,
        early_models: dict[str, PVGroupModel],
    ) -> dict[str, Any]:
        return {
            "train_rows": int(len(train)),
            "validation_rows": int(len(validation)),
            "phase_2": "train_plus_validation_refit",
            "best_iterations": {
                name: model.best_iteration for name, model in early_models.items()
            },
            "interval_calibration": self.interval_calibration,
        }

    @staticmethod
    def _require_columns(frame: pd.DataFrame, columns: list[str]) -> None:
        missing = sorted(column for column in columns if column not in frame.columns)
        if missing:
            raise KeyError(f"Missing configured features: {missing}")

    @staticmethod
    def _importance_frame(model: LGBMRegressor, features: list[str], *, prefix: str) -> pd.DataFrame:
        booster = model.booster_
        gain = booster.feature_importance(importance_type="gain")
        split = booster.feature_importance(importance_type="split")
        total = float(gain.sum())
        return pd.DataFrame(
            {
                "model_part": prefix,
                "feature": features,
                "importance_gain": gain,
                "importance_split": split,
                "importance_gain_pct": np.where(total > 0, gain / total, 0.0),
            }
        )

    def _save_feature_importance(self, output_dir: Path) -> None:
        if not self._importance_parts:
            return
        path = output_dir / "artifacts" / self.config.output.feature_importance_filename
        path.parent.mkdir(parents=True, exist_ok=True)
        frame = pd.concat(self._importance_parts, ignore_index=True)
        frame.sort_values(["model_part", "importance_gain"], ascending=[True, False]).to_csv(path, index=False)
