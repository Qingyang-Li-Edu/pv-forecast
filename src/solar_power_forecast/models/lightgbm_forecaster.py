"""PV LightGBM forecaster implementations."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from dataclasses import dataclass
from lightgbm import LGBMRegressor

from solar_power_forecast.configs import PipelineConfig
from solar_power_forecast.data.data_schema import PVForecastDataset
from solar_power_forecast.evaluation import rmse
from solar_power_forecast.features import FeatureScaler
from solar_power_forecast.models.base_forecaster import BaseForecastModel, ForecastFrame

logger = logging.getLogger(__name__)


@dataclass
class PVGroupModel:
    name: str
    features: list[str]
    model: LGBMRegressor
    target_type: str = "residual"
    best_iteration: int | None = None

    def predict_power(self, df: pd.DataFrame, *, capacity_kw: float, pred_csi_clip_max: float) -> np.ndarray:
        raw_pred = self.model.predict(df[self.features])
        if self.target_type == "residual":
            pred_csi = df["csi_issue"].to_numpy(dtype=np.float64) + raw_pred
        elif self.target_type == "direct_csi":
            pred_csi = raw_pred
        else:
            raise ValueError(f"Unsupported target_type: {self.target_type}")
        pred_csi = np.clip(pred_csi, 0.0, pred_csi_clip_max)
        return np.clip(pred_csi * df["p_clear_target"].to_numpy(dtype=np.float64), 0.0, capacity_kw)


def compute_target(df: pd.DataFrame, target_type: str) -> np.ndarray:
    if target_type == "residual":
        return df["csi_target"].to_numpy(np.float64) - df["csi_issue"].to_numpy(np.float64)
    if target_type == "direct_csi":
        return df["csi_target"].to_numpy(np.float64)
    raise ValueError(f"Unsupported target_type: {target_type}")


def fit_group_model(
    train_df: pd.DataFrame,
    *,
    name: str,
    features: list[str],
    params: dict,
    target_type: str = "residual",
    eval_df: pd.DataFrame | None = None,
) -> PVGroupModel:
    model = LGBMRegressor(**params)
    y_train = compute_target(train_df, target_type)
    fit_kwargs: dict = {}
    if eval_df is not None and not eval_df.empty:
        y_eval = compute_target(eval_df, target_type)
        fit_kwargs["eval_set"] = [(eval_df[features], y_eval)]
        fit_kwargs["eval_metric"] = "rmse"
        fit_kwargs["callbacks"] = [
            lgb.early_stopping(stopping_rounds=50, verbose=True),
            lgb.log_evaluation(period=100),
        ]
    model.fit(train_df[features], y_train, **fit_kwargs)
    return PVGroupModel(
        name=name,
        features=features,
        model=model,
        target_type=target_type,
        best_iteration=getattr(model, "best_iteration_", None),
    )


class PVLightGBMForecaster(BaseForecastModel):
    """Train and predict the PV LightGBM variants used by the reports."""

    def __init__(self, config: PipelineConfig):
        self.config = config
        self._features: list[str] = list(config.model.features)
        self._architecture: str = config.model.architecture
        # Fitted state — populated by fit()
        self._group_model: PVGroupModel | None = None
        self._scaler: FeatureScaler | None = None
        self._horizon_models: dict[int, tuple[LGBMRegressor, bool]] | None = None
        self._importance_parts: list[pd.DataFrame] = []
        self._training_summary: dict[str, Any] | None = None
        # Post-predict state
        self.interval_offsets: dict[str, float] = {}
        self._fitted = False

    def required_feature_columns(self) -> list[str]:
        return list(self._features)

    def fit(
        self,
        train: PVForecastDataset,
        val: PVForecastDataset | None = None,
    ) -> PVLightGBMForecaster:
        train_df = train.frame
        val_df = val.frame if val is not None else pd.DataFrame()
        if self._architecture == "multi_horizon_unified":
            self._fit_multi_horizon_unified(train_df, val_df)
        elif self._architecture == "per_horizon":
            self._fit_per_horizon(train_df, val_df)
        elif self._architecture == "single_model":
            self._fit_single_model(train_df)
        else:
            raise ValueError(f"Unsupported architecture={self._architecture}")
        self._fitted = True
        return self

    def predict(self, test: PVForecastDataset) -> ForecastFrame:
        if not self._fitted:
            raise RuntimeError("Model must be fitted before predict")
        test_df = test.frame
        if self._architecture == "multi_horizon_unified":
            forecast = self._predict_multi_horizon_unified(test_df)
        elif self._architecture == "per_horizon":
            forecast = self._predict_per_horizon(test_df)
        elif self._architecture == "single_model":
            forecast = self._predict_single_model(test_df)
        else:
            raise ValueError(f"Unsupported architecture={self._architecture}")
        forecast = self._add_horizon_intervals(forecast)
        return ForecastFrame(frame=forecast)

    def save(self, output_dir: str | Path) -> dict[str, Path]:
        output_dir = Path(output_dir)
        model_dir = output_dir / "model"
        model_dir.mkdir(parents=True, exist_ok=True)
        paths: dict[str, Path] = {}
        if self._architecture == "multi_horizon_unified":
            model_path = model_dir / "model.joblib"
            joblib.dump(self._group_model, model_path)
            paths["model"] = model_path
            if self._scaler is not None and self._scaler.is_enabled:
                scaler_path = model_dir / "feature_scalers.joblib"
                self._scaler.save(scaler_path)
                paths["scalers"] = scaler_path
        elif self._architecture == "per_horizon":
            for horizon, (model, _) in (self._horizon_models or {}).items():
                model_path = model_dir / f"h{horizon}_model.joblib"
                joblib.dump({"model": model, "features": self._features}, model_path)
                paths[f"h{horizon}_model"] = model_path
        elif self._architecture == "single_model":
            model_path = model_dir / "model.joblib"
            joblib.dump(self._group_model, model_path)
            paths["model"] = model_path
        self._save_feature_importance(output_dir)
        if self._training_summary is not None:
            summary_path = output_dir / "artifacts" / "training_summary.json"
            summary_path.parent.mkdir(parents=True, exist_ok=True)
            summary_path.write_text(
                json.dumps(self._training_summary, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        return paths

    # ------------------------------------------------------------------
    # multi_horizon_unified
    # ------------------------------------------------------------------

    def _fit_multi_horizon_unified(self, train_df: pd.DataFrame, val_df: pd.DataFrame) -> None:
        features = self._features
        self._require_columns(train_df, features)
        gen_train = train_df.loc[train_df["is_generation_time"]].copy()
        gen_val = val_df.loc[val_df["is_generation_time"]].copy() if not val_df.empty else val_df
        final_train = pd.concat([gen_train, gen_val], ignore_index=True) if not gen_val.empty else gen_train
        scaler = FeatureScaler.from_config(self.config)
        scaler.fit(gen_train)
        self._scaler = scaler
        train_scaled = scaler.transform(gen_train)
        val_scaled = scaler.transform(gen_val) if not gen_val.empty else gen_val
        final_scaled = scaler.transform(final_train)
        early = fit_group_model(
            train_scaled,
            name=f"{self.config.site_name}_ultra_short",
            features=features,
            params=dict(self.config.model.params),
            target_type=self.config.model.target_type,
            eval_df=val_scaled if not val_scaled.empty else None,
        )
        final_params = dict(self.config.model.params)
        if early.best_iteration is not None:
            final_params["n_estimators"] = int(early.best_iteration)
        self._group_model = fit_group_model(
            final_scaled,
            name=f"{self.config.site_name}_ultra_short",
            features=features,
            params=final_params,
            target_type=self.config.model.target_type,
        )
        self._importance_parts = [self._importance_frame(self._group_model.model, features, prefix="unified")]
        self._training_summary = {
            "train_rows": int(len(train_df)),
            "validation_rows": int(len(val_df)),
            "best_iteration": int(early.best_iteration) if early.best_iteration is not None else None,
        }

    def _predict_multi_horizon_unified(self, test_df: pd.DataFrame) -> pd.DataFrame:
        scaled_test = self._scaler.transform(test_df.copy())
        gate_mask = self._generation_gate(scaled_test)
        pred = np.zeros(len(scaled_test), dtype=np.float64)
        if gate_mask.any():
            pred[gate_mask] = self._group_model.predict_power(
                scaled_test.loc[gate_mask],
                capacity_kw=self.config.data.capacity_kw,
                pred_csi_clip_max=self.config.data.pred_csi_clip_max,
            )
        forecast = test_df.copy().reset_index(drop=True)
        forecast["pred_power"] = pred
        forecast["gate_pass"] = gate_mask
        sp = np.clip(
            forecast["csi_issue"].to_numpy(float) * forecast["p_clear_target"].to_numpy(float),
            0.0,
            self.config.data.capacity_kw,
        )
        forecast["baseline_smart_persistence"] = np.where(gate_mask, sp, 0.0)
        forecast["model_group"] = "unified"
        return forecast

    # ------------------------------------------------------------------
    # per_horizon
    # ------------------------------------------------------------------

    def _fit_per_horizon(self, train_df: pd.DataFrame, val_df: pd.DataFrame) -> None:
        features = self._features
        self._require_columns(train_df, features)
        gen_train = train_df.loc[train_df["is_generation_time"]].copy()
        gen_val = val_df.loc[val_df["is_generation_time"]].copy() if not val_df.empty else val_df
        final_train = pd.concat([gen_train, gen_val], ignore_index=True) if not gen_val.empty else gen_train
        self._horizon_models = {}
        self._importance_parts = []
        for horizon in self.config.scale.horizon_minutes:
            h_train = gen_train.loc[gen_train["horizon_min"] == horizon].copy()
            h_val = gen_val.loc[gen_val["horizon_min"] == horizon].copy() if not gen_val.empty else gen_val
            y_train = h_train["csi_target"].to_numpy(float) - h_train["csi_issue"].to_numpy(float)
            params = dict(self.config.model.params)
            early_model = LGBMRegressor(**params)
            fit_kwargs: dict[str, Any] = {}
            if not h_val.empty:
                y_val = h_val["csi_target"].to_numpy(float) - h_val["csi_issue"].to_numpy(float)
                fit_kwargs["eval_set"] = [(h_val[features], y_val)]
                fit_kwargs["eval_metric"] = "rmse"
                fit_kwargs["callbacks"] = [
                    lgb.early_stopping(stopping_rounds=50, verbose=True),
                    lgb.log_evaluation(period=100),
                ]
            early_model.fit(h_train[features], y_train, **fit_kwargs)
            final_params = dict(params)
            final_params["n_estimators"] = getattr(early_model, "best_iteration_", None) or params["n_estimators"]
            model = LGBMRegressor(**final_params)
            h_final = final_train.loc[final_train["horizon_min"] == horizon].copy()
            y_final = h_final["csi_target"].to_numpy(float) - h_final["csi_issue"].to_numpy(float)
            model.fit(h_final[features], y_final)
            use_sp_fallback = False
            if not h_val.empty:
                val_pred = self._predict_residual_model(model, h_val, features, self.config.data.csi_clip_max)
                val_sp = np.clip(
                    h_val["csi_issue"].to_numpy(float) * h_val["p_clear_target"].to_numpy(float),
                    0.0,
                    self.config.data.capacity_kw,
                )
                use_sp_fallback = rmse(h_val["target"].to_numpy(float), val_pred) > rmse(
                    h_val["target"].to_numpy(float),
                    val_sp,
                )
            self._horizon_models[int(horizon)] = (model, use_sp_fallback)
            self._importance_parts.append(self._importance_frame(model, features, prefix=f"h{int(horizon)}"))

    def _predict_per_horizon(self, test_df: pd.DataFrame) -> pd.DataFrame:
        features = self._features
        pred_parts: list[pd.DataFrame] = []
        for horizon in self.config.scale.horizon_minutes:
            model, use_sp_fallback = self._horizon_models[int(horizon)]
            h_test = test_df.loc[test_df["horizon_min"] == horizon].copy()
            sp = np.clip(
                h_test["csi_issue"].to_numpy(float) * h_test["p_clear_target"].to_numpy(float),
                0.0,
                self.config.data.capacity_kw,
            )
            model_pred = self._predict_residual_model(model, h_test, features, self.config.data.csi_clip_max)
            h_test["baseline_smart_persistence"] = sp
            h_test["pred_power_raw_model"] = model_pred
            h_test["single_point_route"] = "smart_persistence_fallback" if use_sp_fallback else "lightgbm"
            h_test["pred_power"] = sp if use_sp_fallback else model_pred
            h_test["gate_pass"] = h_test["is_generation_time"].astype(bool)
            h_test["model_group"] = f"h{int(horizon)}"
            pred_parts.append(h_test)
        return pd.concat(pred_parts, ignore_index=True)

    # ------------------------------------------------------------------
    # single_model
    # ------------------------------------------------------------------

    def _fit_single_model(self, train_df: pd.DataFrame) -> None:
        features = self._features
        self._require_columns(train_df, features)
        fit_df = train_df.copy().dropna(subset=features + ["csi_target", "p_clear_target"])
        n_val = min(len(fit_df) // 5, 50000)
        val_df = fit_df.tail(n_val) if n_val else fit_df.iloc[0:0].copy()
        train_fit = fit_df.head(len(fit_df) - n_val) if n_val else fit_df
        self._group_model = fit_group_model(
            train_fit,
            name=f"{self.config.site_name}_{self.config.scale.name}",
            features=features,
            params=dict(self.config.model.params),
            target_type=self.config.model.target_type,
            eval_df=val_df if not val_df.empty else None,
        )
        self._importance_parts = [self._importance_frame(self._group_model.model, features, prefix="single_model")]

    def _predict_single_model(self, test_df: pd.DataFrame) -> pd.DataFrame:
        forecast = test_df.copy().reset_index(drop=True)
        forecast["pred_power"] = self._group_model.predict_power(
            forecast,
            capacity_kw=self.config.data.capacity_kw,
            pred_csi_clip_max=self.config.data.pred_csi_clip_max,
        )
        sp = np.clip(
            forecast["csi_issue"].to_numpy(float) * forecast["p_clear_target"].to_numpy(float),
            0.0,
            self.config.data.capacity_kw,
        )
        gen_mask = forecast["is_generation_time"].to_numpy(bool)
        forecast["baseline_smart_persistence"] = np.where(gen_mask, sp, 0.0)
        forecast["gate_pass"] = forecast["is_generation_time"].astype(bool)
        forecast["model_group"] = "single_model"
        return forecast

    # ------------------------------------------------------------------
    # Shared helpers
    # ------------------------------------------------------------------

    def _predict_residual_model(
        self,
        model: LGBMRegressor,
        frame: pd.DataFrame,
        features: list[str],
        clip_max: float,
    ) -> np.ndarray:
        residual = model.predict(frame[features])
        pred_csi = np.clip(frame["csi_issue"].to_numpy(float) + residual, 0.0, clip_max)
        return np.clip(pred_csi * frame["p_clear_target"].to_numpy(float), 0.0, self.config.data.capacity_kw)

    def _generation_gate(self, frame: pd.DataFrame) -> np.ndarray:
        if "p_clear_target" not in frame.columns:
            return np.ones(len(frame), dtype=bool)
        return frame["p_clear_target"].to_numpy(float) > float(self.config.data.gate_threshold_kw)

    def _add_horizon_intervals(self, frame: pd.DataFrame) -> pd.DataFrame:
        out = frame.copy()
        widths = out.groupby("horizon_min").apply(
            lambda group: float(
                np.quantile(
                    np.abs(group["pred_power"].to_numpy(float) - group["target"].to_numpy(float)),
                    self.config.postprocess.interval_quantile,
                )
            ),
            include_groups=False,
        )
        widths = widths.sort_index().cummax()
        self.interval_offsets = {str(int(horizon)): float(width) for horizon, width in widths.to_dict().items()}
        width = out["horizon_min"].map(widths.to_dict()).to_numpy(float)
        out["pred_p10"] = np.maximum(0.0, out["pred_power"].to_numpy(float) - width)
        out["pred_p90"] = out["pred_power"].to_numpy(float) + width
        return out

    def _require_columns(self, frame: pd.DataFrame, columns: list[str]) -> None:
        missing = sorted(col for col in columns if col not in frame.columns)
        if missing:
            raise KeyError(f"Missing configured features: {missing}")

    def _importance_frame(self, model: Any, features: list[str], *, prefix: str) -> pd.DataFrame:
        booster = model.booster_ if hasattr(model, "booster_") else model.model.booster_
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
        artifacts_dir = output_dir / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        frame = pd.concat(self._importance_parts, ignore_index=True)
        path = artifacts_dir / self.config.output.feature_importance_filename
        frame.sort_values(["model_part", "importance_gain"], ascending=[True, False]).to_csv(path, index=False)
