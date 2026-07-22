from __future__ import annotations

import pandas as pd

from scripts import setup_data_links


def test_merge_stanford_pv_cleans_and_aggregates_three_years(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(setup_data_links, "PROJECT_ROOT", tmp_path)
    pv_dir = tmp_path / "stanford" / "pv"
    pv_dir.mkdir(parents=True)

    yearly_rows = {
        "2017_pv_raw.csv": [
            {"Date": "2017-01-01 00:02", "Huang_E4102_kW": -2, "unused": "a"},
            {"Date": "invalid-time", "Huang_E4102_kW": 4, "unused": "b"},
            {"Date": "2017-01-01 00:01", "Huang_E4102_kW": 1, "unused": "c"},
        ],
        "2018_pv_raw.csv": [
            {"Date": "2017-01-01 00:01", "Huang_E4102_kW": 3, "unused": "d"},
            {"Date": "2018-01-01 00:01", "Huang_E4102_kW": "invalid-power", "unused": "e"},
            {"Date": "2018-01-01 00:02", "Huang_E4102_kW": 5, "unused": "f"},
        ],
        "2019_pv_raw.csv": [
            {"Date": "2019-01-01 00:01", "Huang_E4102_kW": 7, "unused": "g"},
        ],
    }
    for filename, rows in yearly_rows.items():
        pd.DataFrame(rows).to_csv(pv_dir / filename, index=False)

    destination = tmp_path / "output" / "pv_all.csv"
    setup_data_links._merge_stanford_pv(tmp_path, destination, dry_run=False)

    result = pd.read_csv(destination)
    parsed_timestamps = pd.to_datetime(result["timestamp"], errors="raise")

    assert list(result.columns) == ["timestamp", "pv_power_kw"]
    assert len(result) == 4
    assert parsed_timestamps.is_monotonic_increasing
    assert parsed_timestamps.is_unique
    assert result["pv_power_kw"].tolist() == [2.0, 0.0, 5.0, 7.0]
    assert parsed_timestamps.tolist() == pd.to_datetime(
        [
            "2017-01-01 00:01",
            "2017-01-01 00:02",
            "2018-01-01 00:02",
            "2019-01-01 00:01",
        ]
    ).tolist()
