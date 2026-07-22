"""Process raw data from ExtDrive and write clean CSVs into data/.

Usage:
    python scripts/setup_data_links.py --ext-drive /Volumes/ExtDrive

After running, data/{site}/raw/ will contain processed CSVs ready for
`solar-forecast build-dataset`. The external drive is no longer needed.

Hangyan files are copied directly. Stanford PV data is merged from three
yearly CSVs and column-renamed to match the expected schema.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data"

HANGYAN_COPIES: list[tuple[str, str]] = [
    ("hangyan/pv_data/processed_data/pv_all.csv", "hangyan/raw/pv_all.csv"),
    ("hangyan/pv_data/processed_data/weather_labels_auto.csv", "hangyan/raw/weather_labels_auto.csv"),
    ("hangyan/weather/weather_full.csv", "hangyan/raw/weather_full.csv"),
]

STANFORD_COPIES: list[tuple[str, str]] = [
    ("stanford/weather/stanford_weather_extended_hourly.csv", "stanford/raw/weather_full.csv"),
    ("stanford/weather/stanford_weather_labels.csv", "stanford/raw/weather_labels_auto.csv"),
]

PARQUET_TO_CSV: list[tuple[str, str]] = [
    ("hangyan/features/image_features_physical_sun_flow.parquet", "hangyan/processed/image_features_physical_sun_flow.csv"),
    ("stanford/features/stanford_image_features.parquet", "stanford/processed/image_features_physical_sun_flow.csv"),
]

STANFORD_PV_YEARS = ["2017_pv_raw.csv", "2018_pv_raw.csv", "2019_pv_raw.csv"]


def _copy(src: Path, dst: Path, dry_run: bool) -> None:
    if not src.exists():
        print(f"  [SKIP] source not found: {src}")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        print(f"  [OK]   already exists: {dst.relative_to(PROJECT_ROOT)}")
        return
    if dry_run:
        print(f"  [DRY]  {dst.relative_to(PROJECT_ROOT)} ← {src}")
    else:
        shutil.copy2(src, dst)
        print(f"  [COPY] {dst.relative_to(PROJECT_ROOT)} ← {src}")


def _parquet_to_csv(src: Path, dst: Path, dry_run: bool) -> None:
    if not src.exists():
        print(f"  [SKIP] source not found: {src}")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        print(f"  [OK]   already exists: {dst.relative_to(PROJECT_ROOT)}")
        return
    if dry_run:
        print(f"  [DRY]  {dst.relative_to(PROJECT_ROOT)} ← {src} (parquet→csv)")
    else:
        df = pd.read_parquet(src)
        df.to_csv(dst, index=False)
        print(f"  [CONV] {dst.relative_to(PROJECT_ROOT)} ← {src} ({len(df)} rows)")


def _merge_stanford_pv(ext_root: Path, dst: Path, dry_run: bool) -> None:
    pv_dir = ext_root / "stanford" / "pv"
    src_files = [pv_dir / name for name in STANFORD_PV_YEARS]
    missing = [f for f in src_files if not f.exists()]
    if missing:
        print(f"  [SKIP] Stanford PV missing: {[str(f) for f in missing]}")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        print(f"  [OK]   already exists: {dst.relative_to(PROJECT_ROOT)}")
        return
    if dry_run:
        print(f"  [DRY]  {dst.relative_to(PROJECT_ROOT)} ← merge {STANFORD_PV_YEARS}")
        return
    frames = []
    for f in src_files:
        df = pd.read_csv(f)
        frames.append(df)
    merged = pd.concat(frames, ignore_index=True)
    merged = merged.rename(columns={"Date": "timestamp", "Huang_E4102_kW": "pv_power_kw"})
    merged = merged[["timestamp", "pv_power_kw"]].copy()
    merged["timestamp"] = pd.to_datetime(merged["timestamp"], errors="coerce")
    merged["pv_power_kw"] = pd.to_numeric(merged["pv_power_kw"], errors="coerce")
    merged = merged.dropna(subset=["timestamp", "pv_power_kw"])
    merged["pv_power_kw"] = merged["pv_power_kw"].clip(lower=0)
    merged = (
        merged.groupby("timestamp", as_index=False)["pv_power_kw"]
        .mean()
        .sort_values("timestamp")
        .reset_index(drop=True)
    )
    merged.to_csv(dst, index=False)
    print(f"  [MERGE] {dst.relative_to(PROJECT_ROOT)} ← {len(frames)} files, {len(merged)} rows")


def main() -> None:
    parser = argparse.ArgumentParser(description="Process raw data from ExtDrive into data/.")
    parser.add_argument("--ext-drive", default="/Volumes/ExtDrive", help="Mount point of the external drive.")
    parser.add_argument("--dry-run", action="store_true", help="Print actions without writing files.")
    args = parser.parse_args()

    ext = Path(args.ext_drive) / "cloud_eye"
    if not ext.exists():
        print(f"ERROR: cloud_eye directory not found at {ext}. Connect the drive and retry.", file=sys.stderr)
        sys.exit(1)

    print(f"ExtDrive: {ext}")
    print(f"data/:    {DATA_ROOT}")
    print()

    print("=== Hangyan (copy) ===")
    for src_rel, dst_rel in HANGYAN_COPIES:
        _copy(ext / src_rel, DATA_ROOT / dst_rel, args.dry_run)

    print()
    print("=== Stanford (copy) ===")
    for src_rel, dst_rel in STANFORD_COPIES:
        _copy(ext / src_rel, DATA_ROOT / dst_rel, args.dry_run)

    print()
    print("=== Stanford PV (merge 3 years) ===")
    _merge_stanford_pv(ext, DATA_ROOT / "stanford/raw/pv_all.csv", args.dry_run)

    print()
    print("=== Image features (parquet → CSV) ===")
    for src_rel, dst_rel in PARQUET_TO_CSV:
        _parquet_to_csv(ext / src_rel, DATA_ROOT / dst_rel, args.dry_run)

    print()
    print("Done. All data written as CSV files in data/.")


if __name__ == "__main__":
    main()
