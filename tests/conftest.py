from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from tests.fixtures.synthetic import (
    write_hangyan_algo_tar as _write_hangyan_algo_tar,
    write_synthetic_pv_csv as _write_synthetic_pv_csv,
    write_synthetic_weather_csv as _write_synthetic_weather_csv,
    write_synthetic_weather_labels_csv as _write_synthetic_weather_labels_csv,
)


ROOT = Path(__file__).resolve().parents[1]
SITES = ("hangyan", "stanford")
SCALES = ("single_point", "ultra_short", "day_ahead", "short_term", "medium_term")

SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# Limit thread count for deterministic test runs
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")


@pytest.fixture
def write_hangyan_algo_tar():
    return _write_hangyan_algo_tar


@pytest.fixture
def write_synthetic_pv_csv():
    return _write_synthetic_pv_csv


@pytest.fixture
def write_synthetic_weather_csv():
    return _write_synthetic_weather_csv


@pytest.fixture
def write_synthetic_weather_labels_csv():
    return _write_synthetic_weather_labels_csv
