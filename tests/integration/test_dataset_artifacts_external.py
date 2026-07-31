from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from solar_power_forecast.configs import DatasetBuildConfig
from solar_power_forecast.data.long_horizon_dataset import _NWP_VARS
from solar_power_forecast.evaluation import audit_medium_term_coverage


ROOT = Path(__file__).resolve().parents[2]
CASES = tuple(
    (site, scale)
    for site in ("hangyan", "stanford")
    for scale in ("single_point", "ultra_short", "day_ahead", "short_term", "medium_term")
)
LONG_SCALES = {"day_ahead", "short_term", "medium_term"}
CORE_COLUMNS = {
    "split",
    "issue_time",
    "target_time",
    "target",
    "csi_target",
    "csi_issue",
    "p_clear_target",
    "is_generation_time",
    "is_csi_outlier",
}
ALLOWED_SPLITS = {
    "train",
    "validation",
    "test",
    "excluded_post_test",
    "excluded_test_issue",
    "excluded_validation_issue",
}


def _flatten_dates(raw: Any) -> set[pd.Timestamp]:
    if not raw:
        return set()
    if isinstance(raw, dict):
        values = [date for dates in raw.values() for date in dates]
    else:
        values = raw
    return {pd.Timestamp(date).normalize() for date in values}


def _manifest_rows(manifest: dict[str, Any]) -> int:
    if "n_rows" in manifest:
        return int(manifest["n_rows"])
    return int(manifest["rows"])


def _validation_dates(config: dict[str, Any], manifest: dict[str, Any]) -> set[pd.Timestamp]:
    if "validation_dates" in manifest:
        return _flatten_dates(manifest["validation_dates"])
    split_path = config["paths"].get("split_path")
    if not split_path:
        return set()
    split_payload = json.loads(Path(split_path).read_text(encoding="utf-8"))
    return _flatten_dates(split_payload.get("validation"))


@pytest.fixture(scope="module")
def staged_dataset_configs() -> dict[tuple[str, str], dict[str, Any]]:
    missing_env = [
        env_name
        for env_name in ("SOLAR_DATA_ROOT", "SOLAR_OUTPUT_ROOT")
        if not os.getenv(env_name)
    ]
    if missing_env:
        pytest.skip(
            "staging dataset artifact contract requires "
            f"{', '.join(missing_env)}; ten dataset CSVs and manifests were not selected"
        )

    configs = {
        (site, scale): DatasetBuildConfig.from_yaml(
            ROOT / f"configs/dataset_build/{site}_{scale}.yaml"
        ).raw
        for site, scale in CASES
    }
    missing_artifacts: list[Path] = []
    for config in configs.values():
        paths = config["paths"]
        for key in ("dataset_path", "feature_manifest_path"):
            path = Path(paths[key])
            if not path.is_file():
                missing_artifacts.append(path)

    if missing_artifacts:
        preview = ", ".join(str(path) for path in missing_artifacts[:4])
        remaining = len(missing_artifacts) - 4
        suffix = f"; and {remaining} more" if remaining > 0 else ""
        pytest.skip(
            "staging dataset artifacts are incomplete: expected ten dataset CSVs and ten manifests "
            f"under SOLAR_DATA_ROOT={os.environ['SOLAR_DATA_ROOT']} and "
            f"SOLAR_OUTPUT_ROOT={os.environ['SOLAR_OUTPUT_ROOT']}; missing {preview}{suffix}"
        )

    return configs


@pytest.mark.parametrize(("site", "scale"), CASES)
def test_rebuilt_dataset_artifact_contract(
    site: str,
    scale: str,
    staged_dataset_configs: dict[tuple[str, str], dict[str, Any]],
) -> None:
    config = staged_dataset_configs[(site, scale)]
    dataset_path = Path(config["paths"]["dataset_path"])
    manifest_path = Path(config["paths"]["feature_manifest_path"])
    assert dataset_path.exists(), f"missing D3 dataset: {dataset_path}"
    assert manifest_path.exists(), f"missing D3 manifest: {manifest_path}"

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    header = list(pd.read_csv(dataset_path, nrows=0).columns)
    expected_columns = set(CORE_COLUMNS)
    if scale in LONG_SCALES:
        expected_columns.update(f"nwp_{column}" for column in _NWP_VARS)
    assert expected_columns.issubset(header)
    assert manifest["columns"] == header
    assert manifest["missing_report"]["total_rows"] == _manifest_rows(manifest)

    use_columns = sorted(expected_columns | {"horizon_min"})
    row_count = 0
    split_counts: Counter[str] = Counter()
    nwp_non_null = Counter()
    issue_min: pd.Timestamp | None = None
    issue_max: pd.Timestamp | None = None
    target_min: pd.Timestamp | None = None
    target_max: pd.Timestamp | None = None
    train_validation_target_max: pd.Timestamp | None = None
    test_target_min: pd.Timestamp | None = None
    medium_term_test_parts: list[pd.DataFrame] = []
    held_out_dates = _flatten_dates(config["split"]["test_dates"])
    if scale in LONG_SCALES:
        validation_dates = _validation_dates(config, manifest)
        assert validation_dates
        held_out_dates.update(validation_dates)

    for chunk in pd.read_csv(dataset_path, usecols=use_columns, chunksize=50_000):
        row_count += len(chunk)
        split_counts.update(chunk["split"].value_counts().to_dict())
        assert set(chunk["split"].dropna()).issubset(ALLOWED_SPLITS)
        assert not chunk[["target", "csi_target", "csi_issue", "p_clear_target"]].isna().any().any()
        csi_outlier = pd.to_numeric(chunk["is_csi_outlier"], errors="raise").dropna()
        assert csi_outlier.isin([0, 1]).all()

        issue_time = pd.to_datetime(chunk["issue_time"], format="mixed", errors="raise")
        target_time = pd.to_datetime(chunk["target_time"], format="mixed", errors="raise")
        assert issue_time.notna().all()
        assert target_time.notna().all()
        issue_min = issue_time.min() if issue_min is None else min(issue_min, issue_time.min())
        issue_max = issue_time.max() if issue_max is None else max(issue_max, issue_time.max())
        target_min = target_time.min() if target_min is None else min(target_min, target_time.min())
        target_max = target_time.max() if target_max is None else max(target_max, target_time.max())
        train_validation_targets = target_time.loc[chunk["split"].isin({"train", "validation"})]
        if not train_validation_targets.empty:
            chunk_max = train_validation_targets.max()
            train_validation_target_max = (
                chunk_max if train_validation_target_max is None else max(train_validation_target_max, chunk_max)
            )
        test_targets = target_time.loc[chunk["split"].eq("test")]
        if not test_targets.empty:
            chunk_min = test_targets.min()
            test_target_min = chunk_min if test_target_min is None else min(test_target_min, chunk_min)

        if scale == "medium_term":
            medium_term_test_parts.append(
                chunk.loc[
                    chunk["split"].eq("test"),
                    ["issue_time", "target_time", "horizon_min"],
                ].copy()
            )

        if scale in LONG_SCALES:
            train_issue_dates = issue_time.loc[chunk["split"].eq("train")].dt.normalize()
            assert not train_issue_dates.isin(held_out_dates).any()
            for column in _NWP_VARS:
                nwp_non_null[column] += int(chunk[f"nwp_{column}"].notna().sum())

    assert row_count > 0
    assert row_count == _manifest_rows(manifest)
    assert dict(split_counts) == {key: int(value) for key, value in manifest["split_counts"].items()}
    assert split_counts["train"] > 0
    assert split_counts["test"] > 0
    assert issue_min is not None and issue_max is not None
    assert target_min is not None and target_max is not None
    assert train_validation_target_max is not None and test_target_min is not None
    assert train_validation_target_max < test_target_min

    start = pd.Timestamp(config["time"]["start"])
    end = pd.Timestamp(config["time"]["end"]).normalize() + pd.Timedelta(days=1)
    assert start <= issue_min < end
    assert start <= target_min < end
    assert issue_max < end
    assert target_max < end
    time_range = manifest["time_range"]
    assert pd.Timestamp(time_range["issue_start"]) == issue_min
    assert pd.Timestamp(time_range["issue_end"]) == issue_max
    assert pd.Timestamp(time_range["target_start"]) == target_min
    assert pd.Timestamp(time_range["target_end"]) == target_max

    if scale in LONG_SCALES:
        assert split_counts["validation"] > 0
        assert int(manifest["validation_rows"]) == split_counts["validation"]
        assert all(nwp_non_null[column] > 0 for column in _NWP_VARS)

    if scale == "medium_term":
        coverage = audit_medium_term_coverage(
            pd.concat(medium_term_test_parts, ignore_index=True),
            expected_target_dates=manifest["configured_test_dates"],
            timezone=config["project"]["timezone"],
            issue_hours_local=manifest["issue_hours"],
        )
        assert coverage["actual_target_dates"] == manifest["configured_test_dates"]
        assert coverage["expected_batch_count"] == 420
        if site == "stanford":
            assert coverage["complete"] is True
            assert coverage["complete_target_day_count"] == 21
            assert coverage["complete_batch_count"] == 420
