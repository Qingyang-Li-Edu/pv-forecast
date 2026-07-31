"""Model-agnostic feature scaler for PV forecasting.

Provides a unified scaling interface that works with any model type
(LightGBM, LSTM, etc.). Fits StandardScaler on training data only,
then transforms all splits consistently.

Backward compatible with existing ``feature_scalers.joblib`` files
(``dict[str, StandardScaler]`` format).
"""

from __future__ import annotations

import fnmatch
import warnings
from pathlib import Path
from typing import TYPE_CHECKING

import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler

if TYPE_CHECKING:
    from solar_power_forecast.configs import PipelineConfig

# Columns that should never be scaled regardless of configuration.
# Binary flags, cyclical encodings, probability outputs, and structural identifiers.
DEFAULT_SKIP_PATTERNS: tuple[str, ...] = (
    "*_missing",
    "*_valid",
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos",
    "weather_soft_*",
    "weather_prev_day_soft_*",
    "is_warmup_period",
    "is_generation_time",
    "horizon_min",
    "horizon_step",
)


class FeatureScaler:
    """Model-agnostic feature scaler.

    ``fit()`` on training data only, ``transform()`` / ``inverse_transform()``
    for all splits. Saved/loaded alongside model artifacts.

    Parameters
    ----------
    columns:
        Explicit list of columns to scale. Only these columns are scaled;
        everything else passes through unchanged. If empty, the scaler is
        effectively a no-op (identity transform).
    skip_patterns:
        Glob patterns for columns that should never be scaled, even if they
        appear in *columns*. Defaults to :data:`DEFAULT_SKIP_PATTERNS`.
    """

    def __init__(
        self,
        columns: list[str] | None = None,
        skip_patterns: tuple[str, ...] = DEFAULT_SKIP_PATTERNS,
    ) -> None:
        self._requested_columns: list[str] = list(columns or [])
        self._skip_patterns: tuple[str, ...] = skip_patterns
        self.scalers_: dict[str, StandardScaler] = {}
        self._fitted: bool = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def is_enabled(self) -> bool:
        """True if there are columns to scale (non-empty after fit)."""
        return bool(self.scalers_)

    @property
    def fitted_columns(self) -> list[str]:
        """Columns that have a fitted scaler."""
        return list(self.scalers_.keys())

    def fit(self, train_df: pd.DataFrame) -> "FeatureScaler":
        """Fit a ``StandardScaler`` per column on *train_df*.

        Only columns that are both in :attr:`_requested_columns` and present
        in *train_df* (and not matching any skip pattern) get a scaler.
        """
        self.scalers_ = {}
        for col in self._requested_columns:
            if col not in train_df.columns:
                continue
            if self._should_skip(col):
                continue
            scaler = StandardScaler()
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="invalid value encountered")
                scaler.fit(train_df[[col]].astype("float64"))
            self.scalers_[col] = scaler
        self._fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply fitted scalers. Columns not in ``scalers_`` pass through."""
        if not self.scalers_:
            return df
        out = df.copy()
        for col, scaler in self.scalers_.items():
            if col in out.columns:
                out[col] = scaler.transform(out[[col]].astype("float64")).ravel()
        return out

    def inverse_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Reverse scaling for columns that were scaled."""
        if not self.scalers_:
            return df
        out = df.copy()
        for col, scaler in self.scalers_.items():
            if col in out.columns:
                out[col] = scaler.inverse_transform(out[[col]].astype("float64")).ravel()
        return out

    # ------------------------------------------------------------------
    # Persistence (backward compatible with dict[str, StandardScaler])
    # ------------------------------------------------------------------

    def save(self, path: Path | str) -> Path:
        """Save as joblib. Output format is ``dict[str, StandardScaler]``.

        This is the same format that ``lightgbm_training.py`` and
        ``online_inference.py`` already use, so existing code can
        ``joblib.load()`` without changes.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.scalers_, path)
        return path

    @classmethod
    def load(cls, path: Path | str) -> "FeatureScaler":
        """Load a saved scaler.

        Accepts both the new ``FeatureScaler`` format and the legacy
        ``dict[str, StandardScaler]`` format (from existing
        ``feature_scalers.joblib`` files).
        """
        obj = joblib.load(path)
        if isinstance(obj, cls):
            return obj
        if isinstance(obj, dict):
            # Legacy format: dict[str, StandardScaler]
            instance = cls(columns=list(obj.keys()))
            instance.scalers_ = obj
            instance._fitted = True
            return instance
        raise TypeError(
            f"Cannot load FeatureScaler from {type(obj).__name__}; "
            f"expected dict[str, StandardScaler] or FeatureScaler"
        )

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_config(cls, config: "PipelineConfig") -> "FeatureScaler":
        """Build from a pipeline config.

        Reads ``config.model.scaling_enabled`` and
        ``config.model.scaling_columns``. If scaling is disabled, returns
        an empty (no-op) scaler.
        """
        if not config.model.scaling_enabled:
            return cls(columns=[])
        columns = list(config.model.scaling_columns)
        skip_patterns = DEFAULT_SKIP_PATTERNS
        if hasattr(config.model, "scaling_skip_patterns") and config.model.scaling_skip_patterns:
            skip_patterns = tuple(config.model.scaling_skip_patterns)
        return cls(columns=columns, skip_patterns=skip_patterns)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _should_skip(self, col: str) -> bool:
        """Check if *col* matches any skip pattern."""
        return any(fnmatch.fnmatch(col, pat) for pat in self._skip_patterns)

    def __repr__(self) -> str:
        n = len(self.scalers_)
        status = "fitted" if self._fitted else "unfitted"
        return f"FeatureScaler({status}, {n} columns)"
