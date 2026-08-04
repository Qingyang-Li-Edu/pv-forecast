"""Validate the portable baseline artifact package."""

from __future__ import annotations

import argparse
import hashlib
from datetime import datetime, timezone
from html.parser import HTMLParser
import json
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pandas as pd
import yaml


SITE_IDS = ("hangyan", "stanford")
ABSOLUTE_PATH_MARKERS = ("/Users/", "/Volumes/", "/home/")


class _LocalResourceParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.resources: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag not in {"a", "img", "link", "script"}:
            return
        values = dict(attrs)
        for key in ("href", "src"):
            value = values.get(key)
            if value:
                self.resources.append(value)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_feature_snapshots(root: Path, manifest: dict) -> dict:
    sites: dict[str, dict] = {}
    for site in SITE_IDS:
        spec = manifest["feature_snapshots"][site]
        relative_path = Path(spec["path"])
        path = root / relative_path
        result = {
            "path": relative_path.as_posix(),
            "exists": path.is_file(),
            "site_scoped": relative_path.parts[-3:-1] == (site, "features"),
        }
        if path.is_file():
            frame = pd.read_parquet(path, columns=["timestamp"])
            timestamps = pd.to_datetime(frame["timestamp"])
            result.update(
                {
                    "rows": int(len(frame)),
                    "rows_match": len(frame) == int(spec["rows"]),
                    "time_start": timestamps.min().isoformat(),
                    "time_end": timestamps.max().isoformat(),
                    "sha256": _sha256(path),
                }
            )
            result["sha256_match"] = result["sha256"] == spec["sha256"]
        result["ok"] = all(
            result.get(key, False)
            for key in ("exists", "site_scoped", "rows_match", "sha256_match")
        )
        sites[site] = result

    unexpected = sorted(
        path.name
        for path in (root / "artifacts/baseline/data").iterdir()
        if path.name not in SITE_IDS and not path.name.startswith(".")
    )
    return {
        "ok": all(result["ok"] for result in sites.values()) and not unexpected,
        "sites": sites,
        "unexpected_entries": unexpected,
    }


def _validate_report_layout(root: Path) -> dict:
    reports_root = root / "artifacts/baseline/reports"
    sites: dict[str, dict] = {}
    for site in SITE_IDS:
        site_dir = reports_root / site
        files = [path for path in site_dir.iterdir() if path.is_file() and not path.name.startswith(".")]
        wrong_prefix = sorted(path.name for path in files if not path.name.startswith(f"{site}_"))
        sites[site] = {
            "path": site_dir.relative_to(root).as_posix(),
            "exists": site_dir.is_dir(),
            "file_count": len(files),
            "wrong_prefix": wrong_prefix,
            "ok": site_dir.is_dir() and not wrong_prefix,
        }

    unexpected = sorted(
        path.name
        for path in reports_root.iterdir()
        if path.is_dir() and path.name not in {*SITE_IDS, "plots"}
    )
    return {
        "ok": all(result["ok"] for result in sites.values()) and not unexpected,
        "sites": sites,
        "unexpected_directories": unexpected,
    }


def _validate_model_layout(root: Path) -> dict:
    models_root = root / "artifacts/baseline/models"
    counts = {site: 0 for site in SITE_IDS}
    unexpected: list[str] = []
    for path in models_root.iterdir():
        if not path.is_file() or path.name.startswith("."):
            continue
        site = next((candidate for candidate in SITE_IDS if path.name.startswith(f"{candidate}_")), None)
        if site is None:
            unexpected.append(path.name)
        else:
            counts[site] += 1
    return {
        "ok": all(counts.values()) and not unexpected,
        "counts": counts,
        "unexpected_files": sorted(unexpected),
    }


def _validate_html_links(root: Path) -> dict:
    broken: list[dict[str, str]] = []
    html_files = sorted((root / "artifacts/baseline/reports").rglob("*.html"))
    html_files += sorted((root / "docs").rglob("*.html"))
    checked = 0
    for html_path in html_files:
        parser = _LocalResourceParser()
        parser.feed(html_path.read_text(encoding="utf-8"))
        for resource in parser.resources:
            if resource.startswith(("#", "data:", "http:", "https:", "mailto:", "javascript:")):
                continue
            target = urlsplit(resource).path
            if not target:
                continue
            checked += 1
            resolved = (html_path.parent / unquote(target)).resolve()
            if not resolved.exists():
                broken.append(
                    {
                        "html": html_path.relative_to(root).as_posix(),
                        "resource": resource,
                    }
                )
    return {"ok": not broken, "html_checked": len(html_files), "links_checked": checked, "broken": broken}


def _validate_portable_metadata(root: Path) -> dict:
    hits: list[dict[str, str | int]] = []
    artifacts_root = root / "artifacts"
    for pattern in ("*.json", "*.md", "*.yaml", "*.yml"):
        for path in artifacts_root.rglob(pattern):
            for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
                if any(marker in line for marker in ABSOLUTE_PATH_MARKERS):
                    hits.append(
                        {
                            "path": path.relative_to(root).as_posix(),
                            "line": line_number,
                        }
                    )
    return {"ok": not hits, "absolute_path_hits": hits}


def validate_baseline(root: Path) -> dict:
    root = root.resolve()
    manifest = yaml.safe_load((root / "artifacts/baseline/MANIFEST.yaml").read_text(encoding="utf-8"))
    checks = {
        "feature_snapshots": _validate_feature_snapshots(root, manifest),
        "model_layout": _validate_model_layout(root),
        "report_layout": _validate_report_layout(root),
        "html_links": _validate_html_links(root),
        "portable_metadata": _validate_portable_metadata(root),
    }
    return {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "ok": all(check["ok"] for check in checks.values()),
        "checks": checks,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args()

    report = validate_baseline(args.root)
    if not args.no_write:
        output = args.root / "artifacts/validation/latest_validation_report.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
