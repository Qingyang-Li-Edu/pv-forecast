"""Unit tests for FeatureScaler."""

from __future__ import annotations

import fnmatch
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from solar_power_forecast.configs import ModelSpecConfig
from solar_power_forecast.features.feature_scaler import (
    DEFAULT_SKIP_PATTERNS,
    FeatureScaler,
)


def _make_sample_df(n: int = 100, seed: int = 42) -> pd.DataFrame:
    """Create a sample dataframe with mixed column types."""
    rng = np.random.RandomState(seed)
    return pd.DataFrame(
        {
            # Continuous features (need scaling)
            "cloud_coverage_proxy": rng.uniform(0, 1, n),
            "weather_shortwave_radiation_lag_0h": rng.uniform(0, 932, n),
            "weather_temperature_2m_lag_0h": rng.uniform(3, 31, n),
            "csi": rng.uniform(0, 1.5, n),
            # Already bounded (cyclical encoding)
            "hour_sin": rng.uniform(-1, 1, n),
            "hour_cos": rng.uniform(-1, 1, n),
            # Binary flags
            "is_generation_time": rng.choice([0, 1], n),
            "sun_region_valid": rng.choice([0, 1], n),
            "cloud_flow_valid": rng.choice([0, 1], n),
            # Missing indicators
            "weather_shortwave_radiation_missing": rng.choice([0, 1], n),
            # Structural
            "horizon_min": rng.choice([1, 2, 5, 15], n),
        }
    )


class TestFeatureScalerFitTransform:
    """Test fit/transform/inverse_transform roundtrip."""

    def test_roundtrip(self):
        df = _make_sample_df()
        columns = ["cloud_coverage_proxy", "weather_shortwave_radiation_lag_0h", "csi"]
        scaler = FeatureScaler(columns=columns)
        scaler.fit(df)

        transformed = scaler.transform(df)
        recovered = scaler.inverse_transform(transformed)

        for col in columns:
            np.testing.assert_allclose(
                recovered[col].values,
                df[col].values,
                atol=1e-10,
                err_msg=f"Roundtrip failed for {col}",
            )

    def test_transform_changes_values(self):
        df = _make_sample_df()
        columns = ["weather_shortwave_radiation_lag_0h", "weather_temperature_2m_lag_0h"]
        scaler = FeatureScaler(columns=columns)
        scaler.fit(df)

        transformed = scaler.transform(df)
        for col in columns:
            # Scaled values should have mean ~0, std ~1
            assert abs(transformed[col].mean()) < 0.1
            assert abs(transformed[col].std() - 1.0) < 0.1

    def test_unscaled_columns_unchanged(self):
        df = _make_sample_df()
        columns = ["cloud_coverage_proxy"]
        scaler = FeatureScaler(columns=columns)
        scaler.fit(df)

        transformed = scaler.transform(df)
        # Columns not in the scale list should be identical
        for col in ["hour_sin", "is_generation_time", "horizon_min"]:
            pd.testing.assert_series_equal(transformed[col], df[col], check_names=True)


class TestFeatureScalerSkipPatterns:
    """Test that binary/missing/cyclical columns are skipped."""

    def test_skips_missing_columns(self):
        df = _make_sample_df()
        # Include a *_missing column in the scale list — it should be skipped
        columns = ["cloud_coverage_proxy", "weather_shortwave_radiation_missing"]
        scaler = FeatureScaler(columns=columns)
        scaler.fit(df)

        assert "cloud_coverage_proxy" in scaler.scalers_
        assert "weather_shortwave_radiation_missing" not in scaler.scalers_

    def test_skips_valid_columns(self):
        df = _make_sample_df()
        columns = ["cloud_coverage_proxy", "sun_region_valid", "cloud_flow_valid"]
        scaler = FeatureScaler(columns=columns)
        scaler.fit(df)

        assert "cloud_coverage_proxy" in scaler.scalers_
        assert "sun_region_valid" not in scaler.scalers_
        assert "cloud_flow_valid" not in scaler.scalers_

    def test_skips_cyclical_encodings(self):
        df = _make_sample_df()
        columns = ["cloud_coverage_proxy", "hour_sin", "hour_cos"]
        scaler = FeatureScaler(columns=columns)
        scaler.fit(df)

        assert "cloud_coverage_proxy" in scaler.scalers_
        assert "hour_sin" not in scaler.scalers_
        assert "hour_cos" not in scaler.scalers_

    def test_skips_binary_flags(self):
        df = _make_sample_df()
        columns = ["cloud_coverage_proxy", "is_generation_time"]
        scaler = FeatureScaler(columns=columns)
        scaler.fit(df)

        assert "cloud_coverage_proxy" in scaler.scalers_
        assert "is_generation_time" not in scaler.scalers_

    def test_skips_structural_columns(self):
        df = _make_sample_df()
        columns = ["cloud_coverage_proxy", "horizon_min"]
        scaler = FeatureScaler(columns=columns)
        scaler.fit(df)

        assert "cloud_coverage_proxy" in scaler.scalers_
        assert "horizon_min" not in scaler.scalers_

    @pytest.mark.parametrize(
        "skip_patterns",
        [DEFAULT_SKIP_PATTERNS, ModelSpecConfig().scaling_skip_patterns],
    )
    def test_skips_previous_day_weather_soft_probabilities(self, skip_patterns: tuple[str, ...]):
        column = "weather_prev_day_soft_0"
        assert any(fnmatch.fnmatch(column, pattern) for pattern in skip_patterns)

        df = _make_sample_df()
        df[column] = np.linspace(0.0, 1.0, len(df))
        scaler = FeatureScaler(columns=[column], skip_patterns=skip_patterns)
        scaler.fit(df)

        assert column not in scaler.scalers_

    def test_custom_skip_patterns(self):
        df = _make_sample_df()
        columns = ["cloud_coverage_proxy", "csi"]
        # Custom skip pattern that skips csi
        scaler = FeatureScaler(columns=columns, skip_patterns=("csi",))
        scaler.fit(df)

        assert "cloud_coverage_proxy" in scaler.scalers_
        assert "csi" not in scaler.scalers_


class TestFeatureScalerPersistence:
    """Test save/load compatibility."""

    def test_save_load_roundtrip(self):
        df = _make_sample_df()
        columns = ["cloud_coverage_proxy", "weather_shortwave_radiation_lag_0h"]
        scaler = FeatureScaler(columns=columns)
        scaler.fit(df)
        transformed_original = scaler.transform(df)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "feature_scalers.joblib"
            scaler.save(path)

            loaded = FeatureScaler.load(path)
            transformed_loaded = loaded.transform(df)

        for col in columns:
            np.testing.assert_allclose(
                transformed_loaded[col].values,
                transformed_original[col].values,
                atol=1e-10,
            )

    def test_loads_legacy_dict_format(self):
        """FeatureScaler.load() can read existing dict[str, StandardScaler] files."""
        df = _make_sample_df()
        columns = ["cloud_coverage_proxy", "weather_shortwave_radiation_lag_0h"]

        # Create legacy format: dict[str, StandardScaler]
        legacy_scalers: dict[str, StandardScaler] = {}
        for col in columns:
            s = StandardScaler()
            s.fit(df[[col]].astype("float64"))
            legacy_scalers[col] = s

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "feature_scalers.joblib"
            joblib.dump(legacy_scalers, path)

            loaded = FeatureScaler.load(path)

        assert isinstance(loaded, FeatureScaler)
        assert set(loaded.fitted_columns) == set(columns)

        # Verify transform produces same results as manual legacy code
        transformed = loaded.transform(df)
        for col in columns:
            expected = legacy_scalers[col].transform(df[[col]].astype("float64")).ravel()
            np.testing.assert_allclose(transformed[col].values, expected, atol=1e-10)

    def test_save_format_is_dict(self):
        """Saved format is dict[str, StandardScaler] for backward compatibility."""
        df = _make_sample_df()
        scaler = FeatureScaler(columns=["cloud_coverage_proxy"])
        scaler.fit(df)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "feature_scalers.joblib"
            scaler.save(path)

            raw = joblib.load(path)

        assert isinstance(raw, dict)
        assert "cloud_coverage_proxy" in raw
        assert isinstance(raw["cloud_coverage_proxy"], StandardScaler)


class TestFeatureScalerEmptyCase:
    """Test behavior when scaling is disabled (no columns)."""

    def test_empty_columns_is_identity(self):
        df = _make_sample_df()
        scaler = FeatureScaler(columns=[])
        scaler.fit(df)

        assert not scaler.is_enabled
        assert scaler.fitted_columns == []

        transformed = scaler.transform(df)
        pd.testing.assert_frame_equal(transformed, df)

    def test_empty_columns_inverse_is_identity(self):
        df = _make_sample_df()
        scaler = FeatureScaler(columns=[])
        scaler.fit(df)

        recovered = scaler.inverse_transform(df)
        pd.testing.assert_frame_equal(recovered, df)

    def test_missing_column_in_df_is_skipped(self):
        """If a requested column doesn't exist in the dataframe, skip it."""
        df = _make_sample_df()
        scaler = FeatureScaler(columns=["nonexistent_column", "cloud_coverage_proxy"])
        scaler.fit(df)

        assert "cloud_coverage_proxy" in scaler.scalers_
        assert "nonexistent_column" not in scaler.scalers_


class TestFeatureScalerRepr:
    """Test string representation."""

    def test_unfitted_repr(self):
        scaler = FeatureScaler(columns=["a", "b"])
        assert "unfitted" in repr(scaler)

    def test_fitted_repr(self):
        df = _make_sample_df()
        scaler = FeatureScaler(columns=["cloud_coverage_proxy"])
        scaler.fit(df)
        assert "fitted" in repr(scaler)
        assert "1 columns" in repr(scaler)
