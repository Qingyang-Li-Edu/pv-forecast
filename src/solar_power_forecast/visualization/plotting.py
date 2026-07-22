"""Optional plotting utilities."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def plot_forecast(frame: pd.DataFrame, path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("matplotlib is required for plot_forecast") from exc
    fig, ax = plt.subplots(figsize=(12, 4))
    sample = frame.sort_values("target_time").head(1000)
    ax.plot(pd.to_datetime(sample["target_time"]), sample["target"], label="target")
    ax.plot(pd.to_datetime(sample["target_time"]), sample["pred_power"], label="pred_power")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output)
    plt.close(fig)
    return output
