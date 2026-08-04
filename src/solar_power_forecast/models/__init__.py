import sys

from solar_power_forecast.models import lightgbm_training
from solar_power_forecast.models.base_forecaster import BaseForecastModel, ForecastFrame
from solar_power_forecast.models.lightgbm_training import PVGroupModel, PVLightGBMForecaster, compute_target, fit_group_model
from solar_power_forecast.models.model_registry import build_model, require_supported_model

# 20260730_retrain_v2 及更早的模型包在 pickle 里记录的模块路径是
# solar_power_forecast.models.lightgbm_forecaster，该模块后来更名为
# lightgbm_training，导致 joblib.load 报 ModuleNotFoundError。
# 注册别名让旧模型包仍可加载；下一轮重训之后可以删除这一行。
sys.modules.setdefault("solar_power_forecast.models.lightgbm_forecaster", lightgbm_training)

__all__ = [
    "BaseForecastModel",
    "ForecastFrame",
    "PVGroupModel",
    "PVLightGBMForecaster",
    "build_model",
    "compute_target",
    "fit_group_model",
    "require_supported_model",
]
