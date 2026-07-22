"""End-to-end demo: fetch weather → build dataset → train → evaluate.

Runs the full pipeline for one site/scale pair. Defaults to hangyan day_ahead.

Usage:
    # Step 1 (first time only): link ExtDrive data to data/
    python scripts/setup_data_links.py --ext-drive /Volumes/ExtDrive

    # Step 2 (first time only): fetch weather from Open-Meteo
    python scripts/run_demo.py --site hangyan --scale day_ahead --fetch-weather

    # Step 3: build the feature CSV
    python scripts/run_demo.py --site hangyan --scale day_ahead --build

    # Step 4: train + evaluate
    python scripts/run_demo.py --site hangyan --scale day_ahead --train

    # Or run steps 2-4 in one shot:
    python scripts/run_demo.py --site hangyan --scale day_ahead --fetch-weather --build --train
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PIPELINE_CONFIGS: dict[str, dict[str, Path]] = {
    "hangyan": {
        "day_ahead": PROJECT_ROOT / "configs/hangyan_day_ahead.yaml",
        "short_term": PROJECT_ROOT / "configs/hangyan_short_term.yaml",
        "medium_term": PROJECT_ROOT / "configs/hangyan_medium_term.yaml",
        "ultra_short": PROJECT_ROOT / "configs/hangyan_ultra_short.yaml",
        "single_point": PROJECT_ROOT / "configs/hangyan_single_point.yaml",
    },
    "stanford": {
        "day_ahead": PROJECT_ROOT / "configs/stanford_day_ahead.yaml",
        "short_term": PROJECT_ROOT / "configs/stanford_short_term.yaml",
        "medium_term": PROJECT_ROOT / "configs/stanford_medium_term.yaml",
        "ultra_short": PROJECT_ROOT / "configs/stanford_ultra_short.yaml",
        "single_point": PROJECT_ROOT / "configs/stanford_single_point.yaml",
    },
}

DATASET_BUILD_CONFIGS: dict[str, dict[str, Path | None]] = {
    "hangyan": {
        "day_ahead": PROJECT_ROOT / "configs/dataset_build/hangyan_day_ahead.yaml",
        "short_term": PROJECT_ROOT / "configs/dataset_build/hangyan_short_term.yaml",
        "medium_term": PROJECT_ROOT / "configs/dataset_build/hangyan_medium_term.yaml",
        "ultra_short": PROJECT_ROOT / "configs/dataset_build/hangyan_ultra_short.yaml",
        "single_point": PROJECT_ROOT / "configs/dataset_build/hangyan_single_point.yaml",
    },
    "stanford": {
        "day_ahead": PROJECT_ROOT / "configs/dataset_build/stanford_day_ahead.yaml",
        "short_term": PROJECT_ROOT / "configs/dataset_build/stanford_short_term.yaml",
        "medium_term": PROJECT_ROOT / "configs/dataset_build/stanford_medium_term.yaml",
        "ultra_short": PROJECT_ROOT / "configs/dataset_build/stanford_ultra_short.yaml",
        "single_point": PROJECT_ROOT / "configs/dataset_build/stanford_single_point.yaml",
    },
}

SCALE_TO_BUILD_ARG: dict[str, str] = {
    "day_ahead": "day_ahead",
    "short_term": "day_ahead",
    "medium_term": "day_ahead",
    "ultra_short": "ultra_short",
    "single_point": "single_point",
}


def _run(cmd: list[str]) -> None:
    print(f"\n$ {' '.join(str(c) for c in cmd)}")
    result = subprocess.run(cmd, cwd=PROJECT_ROOT)
    if result.returncode != 0:
        sys.exit(result.returncode)


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end PV forecast demo.")
    parser.add_argument("--site", default="hangyan", choices=list(PIPELINE_CONFIGS), help="Site name.")
    parser.add_argument(
        "--scale",
        default="day_ahead",
        choices=["day_ahead", "short_term", "medium_term", "ultra_short", "single_point"],
        help="Forecast scale.",
    )
    parser.add_argument("--fetch-weather", action="store_true", help="Fetch weather from Open-Meteo.")
    parser.add_argument("--build", action="store_true", help="Build feature dataset.")
    parser.add_argument("--train", action="store_true", help="Train model and evaluate.")
    parser.add_argument("--all", dest="run_all", action="store_true", help="Equivalent to --fetch-weather --build --train.")
    args = parser.parse_args()

    if args.run_all:
        args.fetch_weather = args.build = args.train = True

    if not any([args.fetch_weather, args.build, args.train]):
        parser.print_help()
        print("\nNo action specified. Use --fetch-weather, --build, --train, or --all.")
        sys.exit(0)

    build_config = DATASET_BUILD_CONFIGS[args.site][args.scale]
    pipeline_config = PIPELINE_CONFIGS[args.site][args.scale]

    if args.fetch_weather:
        if build_config is None or not build_config.exists():
            print(f"ERROR: dataset build config not found: {build_config}", file=sys.stderr)
            sys.exit(1)
        _run(["solar-forecast", "fetch-weather", str(build_config)])

    if args.build:
        if build_config is None or not build_config.exists():
            print(f"ERROR: dataset build config not found: {build_config}", file=sys.stderr)
            sys.exit(1)
        scale_arg = SCALE_TO_BUILD_ARG[args.scale]
        _run(["solar-forecast", "build-dataset", str(build_config), "--scale", scale_arg])

    if args.train:
        if not pipeline_config.exists():
            print(f"ERROR: pipeline config not found: {pipeline_config}", file=sys.stderr)
            sys.exit(1)
        _run(["solar-forecast", "run-config", str(pipeline_config)])


if __name__ == "__main__":
    main()
