from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = ROOT / "notebooks/01_run_all_pipelines.ipynb"


def _cell_source(index: int) -> str:
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    return "".join(notebook["cells"][index]["source"])


def test_summary_cell_handles_error_rows_with_missing_metric_columns():
    displayed = []
    namespace = {
        "pd": pd,
        "run_summary": [
            {
                "site": "hangyan",
                "scale": "single_point",
                "architecture": "per_horizon",
                "elapsed_s": 1.0,
                "status": "ERROR: synthetic failure",
            }
        ],
        "display": displayed.append,
    }

    exec(compile(_cell_source(8), str(NOTEBOOK_PATH), "exec"), namespace)

    assert len(displayed) == 2
    assert displayed[0].loc[0, "status"] == "ERROR: synthetic failure"


def test_visualization_cell_handles_missing_smart_persistence_lambda(monkeypatch):
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    monkeypatch.setattr(plt, "show", lambda: None)
    namespace = {
        "np": np,
        "pd": pd,
        "plt": plt,
        "run_summary": [
            {
                "site": "hangyan",
                "scale": "single_point",
                "model_lambda": 88.0,
                "smart_persistence_lambda": None,
                "rmse": 10.0,
                "elapsed_s": 1.0,
                "status": "OK",
            }
        ],
    }

    exec(compile(_cell_source(12), str(NOTEBOOK_PATH), "exec"), namespace)


def test_conclusion_cell_fails_when_any_experiment_failed():
    namespace = {
        "json": json,
        "RUN_ID": "test-run",
        "run_summary": [
            {
                "elapsed_s": 1.0,
                "status": "ERROR: synthetic failure",
            }
        ],
    }

    with pytest.raises(AssertionError, match="1"):
        exec(compile(_cell_source(14), str(NOTEBOOK_PATH), "exec"), namespace)
