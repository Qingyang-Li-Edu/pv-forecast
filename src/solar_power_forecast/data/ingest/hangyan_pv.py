"""Parse Hangyan inverter algo.log archives into a standardised PV CSV.

Each batch can be a directory or ZIP archive containing hourly ``tar.gz``
files. Folder names are not trusted as dates; every extracted record is
grouped using its own log timestamp. Every hourly archive can contain an
outer ``algo.log`` plus an inner ``*.tar.gz`` whose log is also parsed.

Supports incremental processing: only dates not already present in the
output CSV are parsed.
"""

from __future__ import annotations

import io
import logging
import re
import tarfile
import zipfile
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path, PurePosixPath

import pandas as pd

log = logging.getLogger(__name__)

_DATE_RE = re.compile(r"\[(\d{4}-\d{2}-\d{2})")
_POWER_TOKEN_RE = r"(?:nan|[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"


def _field_power_pattern(field: str) -> re.Pattern[str]:
    """Match a field's timestamp and power token, including explicit NaN."""
    return re.compile(
        rf"\[(\d{{4}}-\d{{2}}-\d{{2}} \d{{2}}:\d{{2}}:\d{{2}})\.\d+\]"
        rf"{re.escape(field)}.*?P=({_POWER_TOKEN_RE})",
        re.IGNORECASE,
    )


_NB2_RE = _field_power_pattern("NB_2")
_HOUR_TAR_RE = re.compile(r"^(\d{2})\.tar\.gz$")

_TOP_LEVEL_TAR_PRIORITY = 3
_EXPANDED_TAR_PRIORITY = 2
_DIRECT_LOG_PRIORITY = 1


def _read_log_text(data: bytes) -> str:
    for enc in ("utf-8", "gbk", "latin-1"):
        try:
            return data.decode(enc)
        except (UnicodeDecodeError, ValueError):
            continue
    return data.decode("latin-1", errors="replace")


def _extract_records(log_text: str, field_re: re.Pattern[str]) -> list[tuple[str, float]]:
    records: list[tuple[str, float]] = []
    for m in field_re.finditer(log_text):
        ts_str, p_str = m.group(1), m.group(2)
        try:
            records.append((ts_str, float(p_str)))
        except ValueError:
            continue
    return records


def _parse_hour_tar(tar_bytes: bytes, field_re: re.Pattern[str]) -> list[tuple[str, float]]:
    """Parse a single ``HH.tar.gz`` and return (timestamp_str, power) pairs."""
    records: list[tuple[str, float]] = []
    try:
        with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tf:
            for member in tf.getmembers():
                if member.name.endswith("algo.log"):
                    data = tf.extractfile(member)
                    if data is None:
                        continue
                    records.extend(_extract_records(_read_log_text(data.read()), field_re))
                elif member.name.endswith(".tar.gz"):
                    inner_f = tf.extractfile(member)
                    if inner_f is None:
                        continue
                    try:
                        with tarfile.open(fileobj=io.BytesIO(inner_f.read()), mode="r:gz") as inner_tf:
                            for inner_member in inner_tf.getmembers():
                                if inner_member.name.endswith("algo.log") or inner_member.name.endswith(".log"):
                                    inner_data = inner_tf.extractfile(inner_member)
                                    if inner_data is None:
                                        continue
                                    records.extend(
                                        _extract_records(_read_log_text(inner_data.read()), field_re)
                                    )
                    except (tarfile.TarError, EOFError):
                        pass
    except (tarfile.TarError, EOFError) as exc:
        log.warning("Skipping corrupt tar: %s", exc)
    return records


def _detect_date(folder_path: Path) -> str | None:
    """Read the first algo.log in a numbered folder to determine the actual date."""
    for hour_name in sorted(folder_path.iterdir()):
        if not hour_name.name.endswith(".tar.gz"):
            continue
        try:
            with tarfile.open(hour_name, mode="r:gz") as tf:
                for member in tf.getmembers():
                    if member.name.endswith("algo.log"):
                        data = tf.extractfile(member)
                        if data is None:
                            continue
                        text = _read_log_text(data.read()[:4096])
                        m = _DATE_RE.search(text)
                        if m:
                            return m.group(1)
        except (tarfile.TarError, EOFError):
            continue
    return None


def _parse_day_folder(
    folder_path: Path,
    field: str = "NB_2",
) -> pd.DataFrame:
    """Parse all 24 hour archives in a numbered folder into a DataFrame."""
    field_re = _field_power_pattern(field)

    all_records: list[tuple[str, float]] = []
    for tar_path in sorted(folder_path.glob("*.tar.gz")):
        all_records.extend(_parse_hour_tar(tar_path.read_bytes(), field_re))

    if not all_records:
        return pd.DataFrame(columns=["timestamp", "pv_power_kw"])

    df = pd.DataFrame(all_records, columns=["timestamp", "pv_power_kw"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"])
    return df


_DATE_FOLDER_RE = re.compile(r"^(\d{2})\.(\d{2})$")


def _iter_day_folders(batch_dir: Path) -> list[tuple[Path, str | None]]:
    """Yield (folder_path, date_hint) for each day-folder in a batch.

    Supports two naming conventions:
      - ``MM.DD`` (e.g. ``02.20``) — date hint is available from the name.
      - Purely numeric (e.g. ``01``) — no date hint; must detect from logs.
    """
    folders: list[tuple[Path, str | None]] = []
    for d in sorted(batch_dir.iterdir()):
        if not d.is_dir():
            continue
        m = _DATE_FOLDER_RE.match(d.name)
        if m:
            folders.append((d, None))
        elif d.name.isdigit():
            folders.append((d, None))
    return folders


def _is_macos_metadata(path: PurePosixPath) -> bool:
    return "__MACOSX" in path.parts or any(part.startswith("._") for part in path.parts)


def _top_level_hour_key(path: PurePosixPath) -> tuple[str, str] | None:
    match = _HOUR_TAR_RE.fullmatch(path.name)
    if match is None:
        return None
    # ``<day>/<hour>/<minute>.tar.gz`` is an expanded child archive, even
    # when its minute filename also looks like an hourly archive name.
    hour_dir = path.parent
    day_dir = hour_dir.parent
    if hour_dir.name.isdigit() and (
        _DATE_FOLDER_RE.fullmatch(day_dir.name) is not None or day_dir.name.isdigit()
    ):
        return None
    return (path.parent.as_posix(), match.group(1))


def _iter_zip_payloads(zip_path: Path) -> Iterator[tuple[bytes, bool, int]]:
    """Yield ZIP payloads with source priorities, ignoring macOS metadata."""
    try:
        with zipfile.ZipFile(zip_path) as archive:
            members = [
                PurePosixPath(name)
                for name in sorted(archive.namelist())
                if not _is_macos_metadata(PurePosixPath(name))
            ]
            for member in members:
                name = member.as_posix()
                top_level_hour = _top_level_hour_key(member)
                if top_level_hour is not None:
                    yield archive.read(name), True, _TOP_LEVEL_TAR_PRIORITY
                    continue
                if name.endswith(".tar.gz"):
                    yield archive.read(name), True, _EXPANDED_TAR_PRIORITY
                    continue
                if member.name != "algo.log":
                    continue
                yield archive.read(name), False, _DIRECT_LOG_PRIORITY
    except (OSError, zipfile.BadZipFile) as exc:
        log.warning("Skipping unreadable ZIP %s: %s", zip_path, exc)


def _iter_zip_tar_bytes(zip_path: Path) -> Iterator[bytes]:
    """Yield tar payloads from a ZIP, retaining the legacy private helper."""
    for payload, is_tar, _priority in _iter_zip_payloads(zip_path):
        if is_tar:
            yield payload


def _iter_hour_payloads(batch_path: Path) -> Iterator[tuple[bytes, bool, int]]:
    """Yield ``(payload, is_tar, priority)`` from an expanded batch or ZIP batch."""
    if batch_path.is_file():
        if batch_path.suffix.lower() == ".zip":
            yield from _iter_zip_payloads(batch_path)
        return

    for folder, _hint in _iter_day_folders(batch_path):
        for entry in sorted(folder.iterdir()):
            if entry.name.startswith("._"):
                continue
            if entry.is_file() and entry.name.endswith(".tar.gz"):
                yield entry.read_bytes(), True, _TOP_LEVEL_TAR_PRIORITY
                continue
            if not entry.is_dir() or not entry.name.isdigit():
                continue

            direct_log = entry / "algo.log"
            if direct_log.is_file():
                yield direct_log.read_bytes(), False, _DIRECT_LOG_PRIORITY
            for tar_path in sorted(entry.glob("*.tar.gz")):
                if tar_path.name.startswith("._"):
                    continue
                yield tar_path.read_bytes(), True, _EXPANDED_TAR_PRIORITY

    for zip_path in sorted(batch_path.glob("*.zip")):
        if not zip_path.name.startswith("._"):
            yield from _iter_zip_payloads(zip_path)


def parse_batch(
    batch_path: Path,
    *,
    field: str = "NB_2",
    snap_freq: str = "1min",
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict[str, pd.DataFrame]:
    """Parse expanded and ZIP batches, grouped by each record's timestamp."""
    field_re = _field_power_pattern(field)
    records_by_date: dict[str, dict[pd.Timestamp, tuple[int, int, float]]] = defaultdict(dict)
    start_key = str(pd.Timestamp(start_date).date()) if start_date else None
    end_key = str(pd.Timestamp(end_date).date()) if end_date else None
    record_order = 0

    for payload, is_tar, priority in _iter_hour_payloads(batch_path):
        if is_tar:
            records = _parse_hour_tar(payload, field_re)
        else:
            records = _extract_records(_read_log_text(payload), field_re)
        if not records:
            continue
        frame = pd.DataFrame(records, columns=["timestamp", "pv_power_kw"])
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
        frame = frame.dropna(subset=["timestamp"])
        frame["timestamp"] = frame["timestamp"].dt.round(snap_freq)
        for timestamp, power in frame.itertuples(index=False, name=None):
            date_str = timestamp.strftime("%Y-%m-%d")
            if start_key and date_str < start_key:
                continue
            if end_key and date_str > end_key:
                continue
            record_order += 1
            existing = records_by_date[date_str].get(timestamp)
            # Payload iterators sort their sources; later matching records win a priority tie.
            candidate_key = (priority, record_order)
            if existing is None or candidate_key >= existing[:2]:
                records_by_date[date_str][timestamp] = (*candidate_key, power)

    results: dict[str, pd.DataFrame] = {}
    for date_str, records in sorted(records_by_date.items()):
        results[date_str] = pd.DataFrame(
            sorted(
                (timestamp, power)
                for timestamp, (_priority, _record_order, power) in records.items()
            ),
            columns=["timestamp", "pv_power_kw"],
        )
    return results


def merge_into_master(
    new_days: dict[str, pd.DataFrame],
    master_path: Path,
) -> pd.DataFrame:
    """Merge new per-day DataFrames into the existing master CSV (or create it)."""
    if master_path.exists():
        existing = pd.read_csv(master_path)
        existing["timestamp"] = pd.to_datetime(existing["timestamp"])
    else:
        existing = pd.DataFrame(columns=["timestamp", "pv_power_kw"])
        existing["timestamp"] = pd.to_datetime(existing["timestamp"])

    frames = [existing]
    existing_dates = set(existing["timestamp"].dt.date.unique()) if not existing.empty else set()

    added_dates: list[str] = []
    for date_str, df in sorted(new_days.items()):
        from datetime import date as date_type
        d = pd.Timestamp(date_str).date()
        frames.append(df)
        if d not in existing_dates:
            added_dates.append(date_str)

    merged = pd.concat(frames, ignore_index=True)
    merged = (
        merged.drop_duplicates(subset="timestamp", keep="last")
        .sort_values("timestamp")
        .reset_index(drop=True)
    )
    return merged, added_dates


def ingest_hangyan_pv(
    cfg: dict,
    *,
    batch_path: Path | None = None,
    data_root: Path | None = None,
) -> dict:
    """Top-level entry: parse raw PV archives → write pv_all.csv.

    Parameters
    ----------
    cfg : dict
        Full ingest config (parsed YAML).
    batch_path : Path, optional
        Specific batch directory to process.  If *None*, scans the
        configured ``raw_data.pv.path`` for all numbered sub-folders.
    data_root : Path
        Project ``data/`` directory (output target).

    Returns
    -------
    dict
        Summary statistics for reporting.
    """
    raw_root = Path(cfg["raw_data"]["root"])
    pv_cfg = cfg["raw_data"]["pv"]
    field = pv_cfg.get("field", "NB_2")
    freq = pv_cfg.get("snap_freq", "1min")
    time_cfg = cfg.get("time", {})
    output_rel = cfg["output"]["pv"]

    if data_root is None:
        data_root = Path.cwd() / "data"
    master_path = data_root / output_rel
    master_path.parent.mkdir(parents=True, exist_ok=True)

    if batch_path is None:
        batch_path = raw_root / pv_cfg["path"]

    if not batch_path.exists():
        log.error("Batch path does not exist: %s", batch_path)
        return {"error": f"path not found: {batch_path}"}

    log.info("Parsing batch: %s (field=%s, snap_freq=%s)", batch_path, field, freq)
    new_days = parse_batch(
        batch_path,
        field=field,
        snap_freq=freq,
        start_date=time_cfg.get("start"),
        end_date=time_cfg.get("end"),
    )

    if not new_days:
        log.warning("No data extracted from batch")
        return {"rows": 0, "days": 0, "new_dates": []}

    merged, added_dates = merge_into_master(new_days, master_path)
    merged.to_csv(master_path, index=False)
    log.info("Wrote %d rows to %s", len(merged), master_path)

    dates = merged["timestamp"].dt.date.unique()
    return {
        "rows": len(merged),
        "days": len(dates),
        "start": str(min(dates)),
        "end": str(max(dates)),
        "new_dates": added_dates,
        "path": str(master_path),
    }
