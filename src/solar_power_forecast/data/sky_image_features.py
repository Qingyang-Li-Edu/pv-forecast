"""Sky-camera physical cloud/sun-ROI feature extraction (fisheye-unwrapped)."""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
import hashlib
import json
import logging
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import pvlib
from PIL import Image, ImageDraw

from solar_power_forecast.data.fisheye_geometry import undistort_fisheye_latlon


logger = logging.getLogger(__name__)


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
_TASK_BATCH_SIZE = 256
_FEATURE_VERSION = "physical_sun_flow_v2"
_TIMESTAMP_CONTRACT = "capture_time_ceil_to_sample_frequency; issue_time_backward_match"
IMAGE_STEM_RE = re.compile(
    r"^(?P<date>\d{4}-\d{2}-\d{2})_(?P<h>\d{2})-(?P<m>\d{2})-(?P<s>\d{2})(?P<fraction>\.\d{1,6})?$"
)
COMPACT_IMAGE_STEM_RE = re.compile(r"^(?P<ymd>\d{8})(?P<h>\d{2})(?P<m>\d{2})(?P<s>\d{2})$")
HANGYAN_DEVICE_TIMESTAMP_RE = re.compile(r"(?<!\d)(?P<stamp>20\d{15})(?!\d)")


def _image_timestamp(path: Path) -> pd.Timestamp | None:
    timestamp, _ = _image_timestamp_and_kind(path)
    return timestamp


def _image_timestamp_and_kind(path: Path) -> tuple[pd.Timestamp | None, str | None]:
    match = IMAGE_STEM_RE.match(path.stem)
    if match:
        return (
            pd.Timestamp(
                f"{match.group('date')} {match.group('h')}:{match.group('m')}:{match.group('s')}{match.group('fraction') or ''}"
            ),
            "canonical",
        )
    compact = COMPACT_IMAGE_STEM_RE.match(path.stem)
    if compact:
        ymd = compact.group("ymd")
        return (
            pd.Timestamp(
                f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:8]} {compact.group('h')}:{compact.group('m')}:{compact.group('s')}"
            ),
            "compact",
        )
    device = HANGYAN_DEVICE_TIMESTAMP_RE.search(path.stem)
    if device:
        stamp = device.group("stamp")
        return (
            pd.to_datetime(stamp[:14], format="%Y%m%d%H%M%S") + pd.Timedelta(milliseconds=int(stamp[14:])),
            "device",
        )
    return None, None


def _image_priority(root: Path, path: Path, kind: str, source_timestamp: pd.Timestamp, bucket: pd.Timestamp) -> tuple[int, int, str]:
    relative = path.relative_to(root).as_posix()
    if kind == "device":
        source_rank = 2
    elif len(path.relative_to(root).parts) == 1:
        source_rank = 0
    else:
        source_rank = 1
    offset_ms = int(abs((source_timestamp - bucket).total_seconds()) * 1000)
    return source_rank, offset_ms, relative


def build_timestamped_image_index(
    root: str | Path,
    *,
    sample_frequency: str | None = None,
) -> pd.DataFrame:
    """Select one reproducible source image for each timestamp.

    Raw capture directories may contain identical timestamped files from
    multiple import batches. The selection remains logical: source images are
    never moved or renamed. A root-level canonical filename wins, followed by
    canonical/compact filenames in subdirectories, then device-native names.
    """
    root = Path(root)
    selected: dict[pd.Timestamp, tuple[tuple[int, int, str], pd.Timestamp, Path, str]] = {}
    counts: dict[pd.Timestamp, int] = {}
    for directory, child_dirs, filenames in os.walk(root):
        child_dirs.sort()
        for filename in sorted(filenames):
            path = Path(directory) / filename
            if path.suffix.lower() not in IMAGE_EXTS or path.name.startswith("._"):
                continue
            timestamp, kind = _image_timestamp_and_kind(path)
            if timestamp is None or kind is None:
                continue
            # A capture can only be used after it has completed.  Minute-level
            # forecast rows therefore see it at the next whole minute.
            bucket = timestamp.ceil(sample_frequency) if sample_frequency else timestamp
            counts[bucket] = counts.get(bucket, 0) + 1
            candidate = (_image_priority(root, path, kind, timestamp, bucket), timestamp, path, kind)
            current = selected.get(bucket)
            if current is None or candidate[0] < current[0]:
                selected[bucket] = candidate

    rows = [
        {
            "timestamp": bucket,
            "source_timestamp": source_timestamp,
            "source_path": str(path),
            "source_kind": kind,
            "duplicate_count": counts[bucket] - 1,
        }
        for bucket, (_priority, source_timestamp, path, kind) in selected.items()
    ]
    return pd.DataFrame(
        rows,
        columns=["timestamp", "source_timestamp", "source_path", "source_kind", "duplicate_count"],
    ).sort_values("timestamp").reset_index(drop=True)


def image_index_fingerprint(image_index: pd.DataFrame) -> str:
    """Return a stable identifier for the selected image sources."""
    if not {"timestamp", "source_path"}.issubset(image_index.columns):
        raise KeyError("image_index must contain timestamp and source_path")
    index = image_index.copy()
    index["timestamp"] = pd.to_datetime(index["timestamp"], format="mixed").astype("datetime64[ns]")
    if "source_timestamp" in index.columns:
        index["source_timestamp"] = pd.to_datetime(index["source_timestamp"], format="mixed").astype("datetime64[ns]")
    else:
        index["source_timestamp"] = index["timestamp"]
    canonical = index[["timestamp", "source_timestamp", "source_path"]].copy()
    canonical["timestamp"] = canonical["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%S.%f")
    canonical["source_timestamp"] = canonical["source_timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%S.%f")
    canonical["source_path"] = canonical["source_path"].astype(str)
    payload = canonical.sort_values(["timestamp", "source_timestamp", "source_path"]).to_csv(index=False, lineterminator="\n")
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def image_feature_checksum(path: str | Path) -> str:
    """Return the content checksum used to publish a feature cache safely."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def image_feature_config_fingerprint(data_cfg: dict[str, Any]) -> str:
    """Return the stable extraction inputs that change image feature values."""
    image_cfg = data_cfg.get("image", data_cfg)
    site = data_cfg.get("site", {})
    project = data_cfg.get("project", {})
    contract = {
        "image": {
            "sample_frequency": image_cfg.get("sample_frequency"),
            "enable_flow": bool(image_cfg.get("enable_flow", True)),
            "fisheye": image_cfg.get("fisheye", {}),
            "sun_roi_radius_px": int(image_cfg.get("sun_roi_radius_px", 12)),
            "flow_width": int(image_cfg.get("flow_width", 80)),
            "flow_height": int(image_cfg.get("flow_height", 40)),
            "flow_max_gap_seconds": float(image_cfg.get("flow_max_gap_seconds", 180.0)),
        },
        "solar_position": {
            "latitude": site.get("latitude"),
            "longitude": site.get("longitude"),
            "altitude_m": site.get("altitude_m"),
            "timezone": project.get("timezone"),
        },
    }
    payload = json.dumps(contract, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def iter_timestamped_images(root: str | Path, *, sample_frequency: str | None = None) -> list[tuple[pd.Timestamp, Path]]:
    index = build_timestamped_image_index(root, sample_frequency=sample_frequency)
    return [(pd.Timestamp(row.timestamp), Path(row.source_path)) for row in index.itertuples(index=False)]


def _rgb_to_v_s(rgb_float: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r, g, b = rgb_float[..., 0], rgb_float[..., 1], rgb_float[..., 2]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    s = np.zeros_like(mx, dtype=np.float64)
    valid = mx > 1e-6
    s[valid] = (mx[valid] - mn[valid]) / mx[valid]
    return mx, s


def _solar_positions(timestamps: pd.Series, cfg: dict[str, Any]) -> pd.DataFrame:
    timezone = cfg["project"]["timezone"]
    times = pd.DatetimeIndex(pd.to_datetime(timestamps))
    if times.tz is None:
        times_local = times.tz_localize(timezone, ambiguous=True, nonexistent="shift_forward")
    else:
        times_local = times.tz_convert(timezone)
    site = pvlib.location.Location(
        float(cfg["site"]["latitude"]),
        float(cfg["site"]["longitude"]),
        altitude=float(cfg["site"]["altitude_m"]),
        tz=timezone,
    )
    solar = site.get_solarposition(times_local)
    return pd.DataFrame(
        {
            "timestamp": pd.DatetimeIndex(times_local).tz_localize(None),
            "solar_azimuth": solar["azimuth"].to_numpy(dtype=np.float64),
            "solar_elevation": solar["elevation"].to_numpy(dtype=np.float64),
        }
    )


def _sun_xy(azimuth: float, elevation: float, width: int, height: int) -> tuple[float, float, int]:
    if not np.isfinite(azimuth) or not np.isfinite(elevation) or elevation <= 0.0:
        return np.nan, np.nan, 0
    x = (azimuth % 360.0) / 360.0 * float(width)
    y = (90.0 - elevation) / 90.0 * float(max(height - 1, 1))
    return x, y, 1 if 0.0 <= x < width and 0.0 <= y < height else 0


def _cloud_mask(unwrapped_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = unwrapped_rgb.astype(np.float64) / 255.0
    gray = x.mean(axis=-1)
    value, saturation = _rgb_to_v_s(x)
    mask = (value > 0.45) & (saturation < 0.45)
    valid = value > 1e-6
    return mask & valid, gray, valid


def _cloud_thickness_proxy(unwrapped_rgb: np.ndarray, cloud_mask: np.ndarray) -> float:
    if not bool(cloud_mask.any()):
        return 0.0
    rgb = unwrapped_rgb.astype(np.float64)
    red = rgb[..., 0]
    blue = rgb[..., 2]
    rbr = red / (blue + 1.0)
    thick = (rbr > 1.2) & (blue < 120.0) & cloud_mask
    return float(thick.sum() / max(float(cloud_mask.sum()), 1.0))


def _roi_mask(shape: tuple[int, int], x: float, y: float, radius: int) -> np.ndarray:
    h, w = shape
    yy, xx = np.ogrid[:h, :w]
    return (xx - x) ** 2 + (yy - y) ** 2 <= float(radius) ** 2


def _flow_features(
    prev_gray: np.ndarray | None,
    gray: np.ndarray,
    valid: np.ndarray,
    sun_x: float,
    sun_y: float,
    *,
    flow_width: int,
    flow_height: int,
) -> dict[str, float]:
    if prev_gray is None:
        return {
            "cloud_flow_dx_mean": 0.0,
            "cloud_flow_dy_mean": 0.0,
            "cloud_flow_speed_mean": 0.0,
            "cloud_flow_toward_sun": 0.0,
            "cloud_flow_valid": 0,
        }
    original_h, original_w = gray.shape
    prev_small = cv2.resize(prev_gray, (flow_width, flow_height), interpolation=cv2.INTER_AREA)
    cur_small = cv2.resize(gray, (flow_width, flow_height), interpolation=cv2.INTER_AREA)
    valid_small = cv2.resize(valid.astype(np.uint8), (flow_width, flow_height), interpolation=cv2.INTER_NEAREST).astype(bool)
    prev = (prev_small * 255.0).astype(np.uint8)
    cur = (cur_small * 255.0).astype(np.uint8)
    flow = cv2.calcOpticalFlowFarneback(prev, cur, None, 0.5, 3, 21, 3, 5, 1.2, 0)
    sample = valid_small
    if not bool(sample.any()):
        return {
            "cloud_flow_dx_mean": 0.0,
            "cloud_flow_dy_mean": 0.0,
            "cloud_flow_speed_mean": 0.0,
            "cloud_flow_toward_sun": 0.0,
            "cloud_flow_valid": 0,
        }
    dx = flow[..., 0][sample]
    dy = flow[..., 1][sample]
    speed = np.hypot(dx, dy)
    toward = 0.0
    if np.isfinite(sun_x) and np.isfinite(sun_y):
        scale_x = flow_width / max(float(original_w), 1.0)
        scale_y = flow_height / max(float(original_h), 1.0)
        sun_x_small = sun_x * scale_x
        sun_y_small = sun_y * scale_y
        yy, xx = np.meshgrid(np.arange(flow_height), np.arange(flow_width), indexing="ij")
        vx = sun_x_small - xx[sample]
        vy = sun_y_small - yy[sample]
        norm = np.hypot(vx, vy)
        good = norm > 1e-6
        if bool(good.any()):
            toward = float(np.mean((dx[good] * vx[good] + dy[good] * vy[good]) / norm[good]))
    return {
        "cloud_flow_dx_mean": float(np.mean(dx)),
        "cloud_flow_dy_mean": float(np.mean(dy)),
        "cloud_flow_speed_mean": float(np.mean(speed)),
        "cloud_flow_toward_sun": toward,
        "cloud_flow_valid": 1,
    }


def _read_unwrapped(path: Path, image_cfg: dict[str, Any]) -> tuple[np.ndarray, Any]:
    with Image.open(path) as im:
        rgb = np.asarray(im.convert("RGB"))
    fisheye = image_cfg["fisheye"]
    return undistort_fisheye_latlon(
        rgb,
        marker_points=fisheye.get("marker_points"),
        radius_ratio=float(fisheye.get("radius_ratio", 0.47)),
        output_width=int(fisheye.get("output_width", 320)),
        output_height=int(fisheye.get("output_height", 160)),
    )


def inspect_fisheye_image(
    data_cfg: dict[str, Any],
    source_image: str | Path,
    output_dir: str | Path,
    *,
    build_config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Write visual calibration evidence for one source image.

    This intentionally reuses the feature extractor's current projection and
    cloud-mask calculations. It only writes the supplied inspection directory.
    """
    image_cfg = data_cfg.get("image") or {}
    if not image_cfg.get("enabled", True):
        raise ValueError("image.enabled must be true for fisheye inspection")
    if "fisheye" not in image_cfg:
        raise KeyError("image.fisheye is required for fisheye inspection")

    source = Path(source_image).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Source image does not exist: {source}")
    timestamp = _image_timestamp(source)
    if timestamp is None:
        raise ValueError(f"Cannot determine capture timestamp from source image name: {source.name}")

    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as image:
        raw_image = image.convert("RGB")
    raw_rgb = np.asarray(raw_image)
    unwrapped, circle = _read_unwrapped(source, image_cfg)
    cloud, _gray, _valid = _cloud_mask(unwrapped)

    solar = _solar_positions(pd.Series([timestamp]), data_cfg).iloc[0]
    sun_x, sun_y, sun_valid = _sun_xy(
        float(solar.solar_azimuth),
        float(solar.solar_elevation),
        unwrapped.shape[1],
        unwrapped.shape[0],
    )

    source_height, source_width = raw_rgb.shape[:2]
    source_side = min(source_width, source_height)
    source_x0 = (source_width - source_side) // 2
    source_y0 = (source_height - source_side) // 2
    output_width = int(image_cfg["fisheye"].get("output_width", 320))
    scale = source_side / float(output_width)
    source_circle = {
        "cx": round(float(source_x0 + (circle.cx + 0.5) * scale - 0.5), 6),
        "cy": round(float(source_y0 + (circle.cy + 0.5) * scale - 0.5), 6),
        "radius": round(float(circle.radius * scale), 6),
    }

    source_circle_path = output / "source_circle.png"
    raw_overlay = raw_image.copy()
    raw_draw = ImageDraw.Draw(raw_overlay)
    raw_draw.ellipse(
        (
            source_circle["cx"] - source_circle["radius"],
            source_circle["cy"] - source_circle["radius"],
            source_circle["cx"] + source_circle["radius"],
            source_circle["cy"] + source_circle["radius"],
        ),
        outline=(255, 64, 32),
        width=max(1, round(source_side / 400)),
    )
    raw_overlay.save(source_circle_path)

    unwrapped_path = output / "unwrapped.png"
    Image.fromarray(unwrapped).save(unwrapped_path)

    cloud_mask_path = output / "cloud_mask.png"
    Image.fromarray((cloud.astype(np.uint8) * 255), mode="L").save(cloud_mask_path)

    sun_roi_path = output / "sun_roi.png"
    sun_overlay = Image.fromarray(unwrapped).convert("RGBA")
    if sun_valid:
        roi_radius = int(image_cfg.get("sun_roi_radius_px", 12))
        roi_draw = ImageDraw.Draw(sun_overlay, mode="RGBA")
        roi_draw.ellipse(
            (sun_x - roi_radius, sun_y - roi_radius, sun_x + roi_radius, sun_y + roi_radius),
            fill=(255, 194, 32, 64),
            outline=(255, 64, 32, 255),
            width=1,
        )
    sun_overlay.convert("RGB").save(sun_roi_path)

    orientation = {
        "projection": "latlon",
        "azimuth_origin": "source_circle_top",
        "azimuth_direction": "clockwise",
        "rotation_degrees": 0.0,
        "flip_horizontal": False,
        "flip_vertical": False,
        "azimuth_offset_degrees": 0.0,
    }
    metadata = {
        "build_config": {
            "path": str(Path(build_config_path).expanduser().resolve()) if build_config_path is not None else None,
        },
        "source_image": {
            "path": str(source),
            "sha256": image_feature_checksum(source),
            "capture_timestamp": timestamp.isoformat(),
        },
        "fisheye": {
            "circle": {
                "cx": round(float(circle.cx), 6),
                "cy": round(float(circle.cy), 6),
                "radius": round(float(circle.radius), 6),
            },
            "circle_in_source": source_circle,
            "radius_ratio": float(image_cfg["fisheye"].get("radius_ratio", 0.47)),
            "marker_points": image_cfg["fisheye"].get("marker_points"),
            "output_width": int(image_cfg["fisheye"].get("output_width", 320)),
            "output_height": int(image_cfg["fisheye"].get("output_height", 160)),
        },
        "orientation": orientation,
        "solar": {
            "azimuth_degrees": float(solar.solar_azimuth),
            "elevation_degrees": float(solar.solar_elevation),
            "sun_x": float(sun_x) if np.isfinite(sun_x) else None,
            "sun_y": float(sun_y) if np.isfinite(sun_y) else None,
            "sun_valid": int(sun_valid),
            "roi_radius_px": int(image_cfg.get("sun_roi_radius_px", 12)),
        },
        "outputs": {
            "directory": str(output),
            "source_circle": str(source_circle_path),
            "unwrapped": str(unwrapped_path),
            "cloud_mask": str(cloud_mask_path),
            "sun_roi": str(sun_roi_path),
            "metadata": str(output / "inspection.json"),
        },
    }
    metadata_path = output / "inspection.json"
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return metadata


def _base_feature_row(
    ts: pd.Timestamp,
    path: Path,
    solar_azimuth: float,
    solar_elevation: float,
    image_cfg: dict[str, Any],
    unwrapped: np.ndarray,
    circle: Any,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    cloud, gray, valid = _cloud_mask(unwrapped)
    sun_x, sun_y, sun_valid = _sun_xy(float(solar_azimuth), float(solar_elevation), unwrapped.shape[1], unwrapped.shape[0])
    roi_radius = int(image_cfg.get("sun_roi_radius_px", 12))
    roi_value = 0.0
    if sun_valid:
        roi = _roi_mask(cloud.shape, sun_x, sun_y, roi_radius)
        if bool(roi.any()):
            roi_value = float(cloud[roi].mean())
    return {
        "timestamp": ts,
        "source_path": str(path),
        "cloud_coverage_proxy": float(cloud[valid].mean()) if bool(valid.any()) else 0.0,
        "cloud_thickness_proxy": _cloud_thickness_proxy(unwrapped, cloud),
        "sun_region_cloud_ratio_physical": roi_value,
        "sun_region_valid": int(sun_valid),
        "sun_x": float(sun_x) if np.isfinite(sun_x) else np.nan,
        "sun_y": float(sun_y) if np.isfinite(sun_y) else np.nan,
        "fisheye_cx": float(circle.cx),
        "fisheye_cy": float(circle.cy),
        "fisheye_radius": float(circle.radius),
    }, gray, valid


def _base_feature_task(task: tuple[str, str, float, float, dict[str, Any]]) -> dict[str, Any] | None:
    ts_raw, path_raw, solar_azimuth, solar_elevation, image_cfg = task
    ts = pd.Timestamp(ts_raw)
    path = Path(path_raw)
    try:
        unwrapped, circle = _read_unwrapped(path, image_cfg)
    except OSError:
        return None
    row, _gray, _valid = _base_feature_row(ts, path, solar_azimuth, solar_elevation, image_cfg, unwrapped, circle)
    return row


def _base_feature_with_flow_state_task(
    task: tuple[str, str, float, float, dict[str, Any]],
) -> tuple[dict[str, Any], np.ndarray, np.ndarray] | None:
    """Extract scalar features and the current flow state from one decode."""
    ts_raw, path_raw, solar_azimuth, solar_elevation, image_cfg = task
    ts = pd.Timestamp(ts_raw)
    path = Path(path_raw)
    try:
        unwrapped, circle = _read_unwrapped(path, image_cfg)
    except OSError:
        return None
    return _base_feature_row(ts, path, solar_azimuth, solar_elevation, image_cfg, unwrapped, circle)


def _flow_task(task: tuple[str | None, str, float, float, dict[str, Any]]) -> dict[str, float]:
    prev_path_raw, path_raw, sun_x, sun_y, image_cfg = task
    try:
        unwrapped, _ = _read_unwrapped(Path(path_raw), image_cfg)
    except OSError:
        return _flow_features(
            None,
            np.zeros((1, 1)),
            np.zeros((1, 1), dtype=bool),
            np.nan,
            np.nan,
            flow_width=int(image_cfg.get("flow_width", 80)),
            flow_height=int(image_cfg.get("flow_height", 40)),
        )
    cloud, gray, valid = _cloud_mask(unwrapped)
    prev_gray = None
    if prev_path_raw is not None:
        try:
            prev_unwrapped, _ = _read_unwrapped(Path(prev_path_raw), image_cfg)
            _, prev_gray, _ = _cloud_mask(prev_unwrapped)
        except OSError:
            prev_gray = None
    return _flow_features(
        prev_gray,
        gray,
        cloud | valid,
        float(sun_x),
        float(sun_y),
        flow_width=int(image_cfg.get("flow_width", 80)),
        flow_height=int(image_cfg.get("flow_height", 40)),
    )


def _flow_from_cached_frame_task(
    task: tuple[np.ndarray | None, np.ndarray, np.ndarray, float, float, dict[str, Any]],
) -> dict[str, float]:
    prev_gray, gray, valid, sun_x, sun_y, image_cfg = task
    return _flow_features(
        prev_gray,
        gray,
        valid,
        float(sun_x),
        float(sun_y),
        flow_width=int(image_cfg.get("flow_width", 80)),
        flow_height=int(image_cfg.get("flow_height", 40)),
    )


def _thickness_task(task: tuple[str, dict[str, Any]]) -> float:
    path_raw, image_cfg = task
    try:
        unwrapped, _ = _read_unwrapped(Path(path_raw), image_cfg)
        cloud, _, _ = _cloud_mask(unwrapped)
        return _cloud_thickness_proxy(unwrapped, cloud)
    except OSError:
        return 0.0


def _map_tasks_in_batches(tasks: list[Any], worker_count: int, fn: Any) -> list[Any]:
    """Run image tasks without creating one future for every source file."""
    if worker_count <= 1:
        return [fn(task) for task in tasks]
    rows: list[Any] = []
    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        for start in range(0, len(tasks), _TASK_BATCH_SIZE):
            batch = tasks[start : start + _TASK_BATCH_SIZE]
            rows.extend(executor.map(fn, batch))
            completed = min(start + len(batch), len(tasks))
            if completed == len(tasks) or completed % (_TASK_BATCH_SIZE * 25) == 0:
                logger.info("Image task progress: %d / %d", completed, len(tasks))
    return rows


def _attach_flow(features: pd.DataFrame, image_cfg: dict[str, Any]) -> pd.DataFrame:
    tasks: list[tuple[str | None, str, float, float, dict[str, Any]]] = []
    prev_path: str | None = None
    prev_ts: pd.Timestamp | None = None
    max_gap = float(image_cfg.get("flow_max_gap_seconds", 180.0))
    for row in features.sort_values("timestamp").itertuples(index=False):
        ts = pd.Timestamp(row.timestamp)
        usable_prev = prev_path if prev_ts is not None and abs((ts - prev_ts).total_seconds()) <= max_gap else None
        tasks.append((usable_prev, str(row.source_path), float(row.sun_x), float(row.sun_y), image_cfg))
        prev_path = str(row.source_path)
        prev_ts = ts
    workers = min(int(image_cfg.get("workers", 8)), max(1, len(tasks)))
    flow_df = pd.DataFrame(_map_tasks_in_batches(tasks, workers, _flow_task))
    return pd.concat([features.reset_index(drop=True), flow_df], axis=1)


def _write_image_feature_metadata(
    output: Path,
    image_cfg: dict[str, Any],
    rows: int,
    *,
    image_index: pd.DataFrame | None = None,
    data_cfg: dict[str, Any] | None = None,
    feature_path: str | Path | None = None,
    metadata_path: str | Path | None = None,
) -> None:
    metadata = {
        "feature_version": _FEATURE_VERSION,
        "timestamp_contract": _TIMESTAMP_CONTRACT,
        "rows": int(rows),
        "image_config": image_cfg,
    }
    if image_index is not None:
        metadata["index_fingerprint"] = image_index_fingerprint(image_index)
    metadata["image_config_fingerprint"] = image_feature_config_fingerprint(data_cfg or image_cfg)
    metadata["feature_sha256"] = image_feature_checksum(feature_path or output)
    Path(metadata_path or output.with_suffix(".meta.json")).write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def validate_image_feature_cache(
    output_path: str | Path,
    image_index: pd.DataFrame,
    data_cfg: dict[str, Any],
) -> None:
    """Reject a cache not generated from the current image selection contract."""
    output = Path(output_path)
    meta_path = output.with_suffix(".meta.json")
    if not meta_path.exists():
        raise RuntimeError(
            f"Image feature cache is missing current extraction metadata: {meta_path}. "
            "Run `solar-forecast extract-image-features <dataset-build-config>` before building a dataset."
        )
    try:
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"Image feature cache has unreadable extraction metadata: {meta_path}. "
            "Run `solar-forecast extract-image-features <dataset-build-config>` before building a dataset."
        ) from exc

    expected_fingerprint = image_index_fingerprint(image_index)
    expected_config_fingerprint = image_feature_config_fingerprint(data_cfg)
    if (
        metadata.get("feature_version") != _FEATURE_VERSION
        or metadata.get("timestamp_contract") != _TIMESTAMP_CONTRACT
        or metadata.get("index_fingerprint") != expected_fingerprint
        or metadata.get("image_config_fingerprint") != expected_config_fingerprint
        or metadata.get("rows") != len(image_index)
        or metadata.get("feature_sha256") != image_feature_checksum(output)
    ):
        raise RuntimeError(
            "Image feature cache metadata does not match the current extraction contract or image index. "
            "Run `solar-forecast extract-image-features <dataset-build-config>` before building a dataset."
        )


@contextmanager
def image_feature_cache_lock(output_path: str | Path):
    """Prevent two extractors from publishing to one feature-cache path."""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    lock_path = output.with_suffix(f"{output.suffix}.lock")
    with lock_path.open("a+", encoding="utf-8") as lock_file:
        try:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Image feature extraction is already running for {output}") from exc
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


@contextmanager
def image_feature_cache_read_lock(output_path: str | Path):
    """Read one coherent image-cache snapshot while excluding a publisher."""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    lock_path = output.with_suffix(f"{output.suffix}.lock")
    with lock_path.open("a+", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_SH)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _publish_image_feature_cache(
    output: Path,
    partial: Path,
    metadata_path: Path,
    metadata_partial: Path,
    *,
    index_path: Path | None = None,
    index_partial: Path | None = None,
) -> None:
    """Publish a coherent cache bundle, restoring the prior bundle on failure."""
    if (index_path is None) != (index_partial is None):
        raise ValueError("index_path and index_partial must be provided together")

    artifacts: list[dict[str, Any]] = [
        {"target": output, "partial": partial},
        {"target": metadata_path, "partial": metadata_partial},
    ]
    if index_path is not None and index_partial is not None:
        artifacts.append({"target": index_path, "partial": index_partial})
    for artifact in artifacts:
        target = artifact["target"]
        artifact["backup"] = target.with_suffix(f"{target.suffix}.rollback")
        artifact["had_target"] = target.exists()
        artifact["moved"] = False
        artifact["published"] = False
        artifact["backup"].unlink(missing_ok=True)

    try:
        for artifact in artifacts:
            if artifact["had_target"]:
                artifact["target"].replace(artifact["backup"])
                artifact["moved"] = True
        for artifact in artifacts:
            artifact["partial"].replace(artifact["target"])
            artifact["published"] = True
    except BaseException as exc:
        rollback_errors: list[BaseException] = []
        for artifact in reversed(artifacts):
            try:
                if artifact["moved"]:
                    artifact["target"].unlink(missing_ok=True)
                    artifact["backup"].replace(artifact["target"])
                elif artifact["published"]:
                    artifact["target"].unlink(missing_ok=True)
            except BaseException as rollback_exc:
                rollback_errors.append(rollback_exc)
        for artifact in artifacts:
            artifact["partial"].unlink(missing_ok=True)
        if rollback_errors:
            raise RuntimeError("Image feature cache publish failed and rollback was incomplete") from exc
        raise
    for artifact in artifacts:
        try:
            artifact["backup"].unlink(missing_ok=True)
        except OSError:
            logger.warning("Leaving stale image-cache rollback file: %s", artifact["backup"])


def _stream_feature_batch(
    batch: pd.DataFrame,
    data_cfg: dict[str, Any],
    executor: ThreadPoolExecutor,
    previous_gray: np.ndarray | None,
    previous_timestamp: pd.Timestamp | None,
) -> tuple[pd.DataFrame, np.ndarray | None, pd.Timestamp | None]:
    image_cfg = data_cfg["image"]
    solar = _solar_positions(batch["timestamp"], data_cfg)
    image_df = batch.merge(solar, on="timestamp", how="left")
    base_tasks = [
        (str(row.timestamp), row.source_path, float(row.solar_azimuth), float(row.solar_elevation), image_cfg)
        for row in image_df.itertuples(index=False)
    ]
    base_results = [result for result in executor.map(_base_feature_with_flow_state_task, base_tasks) if result is not None]
    if not base_results:
        return pd.DataFrame(), previous_gray, previous_timestamp

    features = pd.DataFrame([row for row, _gray, _valid in base_results]).sort_values("timestamp").reset_index(drop=True)
    flow_state = {
        (pd.Timestamp(row["timestamp"]), str(row["source_path"])): (gray, valid)
        for row, gray, valid in base_results
    }
    if bool(image_cfg.get("enable_flow", True)):
        flow_tasks: list[tuple[np.ndarray | None, np.ndarray, np.ndarray, float, float, dict[str, Any]]] = []
        max_gap = float(image_cfg.get("flow_max_gap_seconds", 180.0))
        for row in features.itertuples(index=False):
            timestamp = pd.Timestamp(row.timestamp)
            current_gray, current_valid = flow_state[(timestamp, str(row.source_path))]
            usable_previous_gray = (
                previous_gray
                if previous_timestamp is not None and abs((timestamp - previous_timestamp).total_seconds()) <= max_gap
                else None
            )
            flow_tasks.append((usable_previous_gray, current_gray, current_valid, float(row.sun_x), float(row.sun_y), image_cfg))
            previous_gray = current_gray
            previous_timestamp = timestamp
        flow_rows = list(executor.map(_flow_from_cached_frame_task, flow_tasks))
        features = pd.concat([features, pd.DataFrame(flow_rows)], axis=1)
    else:
        features["cloud_flow_dx_mean"] = 0.0
        features["cloud_flow_dy_mean"] = 0.0
        features["cloud_flow_speed_mean"] = 0.0
        features["cloud_flow_toward_sun"] = 0.0
        features["cloud_flow_valid"] = 0
        last = features.iloc[-1]
        previous_gray = None
        previous_timestamp = pd.Timestamp(last.timestamp)
    return features, previous_gray, previous_timestamp


def stream_physical_image_features(
    data_cfg: dict[str, Any],
    *,
    image_index: pd.DataFrame,
    output_path: str | Path | None = None,
    batch_size: int = _TASK_BATCH_SIZE,
    acquire_lock: bool = True,
    index_path: str | Path | None = None,
    index_partial: str | Path | None = None,
) -> int:
    """Build a complete cloud-feature cache without retaining all image tasks in memory."""
    output = Path(output_path or data_cfg["paths"]["image_feature_path"])
    index_target = Path(index_path) if index_path is not None else None
    index_temp = Path(index_partial) if index_partial is not None else None
    if acquire_lock:
        with image_feature_cache_lock(output):
            return _stream_physical_image_features(
                data_cfg,
                image_index,
                output,
                batch_size,
                index_path=index_target,
                index_partial=index_temp,
            )
    return _stream_physical_image_features(
        data_cfg,
        image_index,
        output,
        batch_size,
        index_path=index_target,
        index_partial=index_temp,
    )


def _stream_physical_image_features(
    data_cfg: dict[str, Any],
    image_index: pd.DataFrame,
    output: Path,
    batch_size: int,
    *,
    index_path: Path | None = None,
    index_partial: Path | None = None,
) -> int:
    """Build a complete cloud-feature cache without retaining all image tasks in memory."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if not {"timestamp", "source_path"}.issubset(image_index.columns):
        raise KeyError("image_index must contain timestamp and source_path")

    image_cfg = data_cfg["image"]
    index = image_index[["timestamp", "source_path"]].copy()
    index["timestamp"] = pd.to_datetime(index["timestamp"]).astype("datetime64[ns]")
    index["source_path"] = index["source_path"].astype(str)
    index = index.sort_values("timestamp").reset_index(drop=True)
    if index.empty:
        raise FileNotFoundError("No timestamped images available for physical feature extraction")
    if index["timestamp"].duplicated().any():
        raise ValueError("image_index must have unique timestamps before feature extraction")

    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(f"{output.suffix}.partial")
    metadata_path = output.with_suffix(".meta.json")
    metadata_partial = metadata_path.with_suffix(f"{metadata_path.suffix}.partial")
    partial.unlink(missing_ok=True)
    metadata_partial.unlink(missing_ok=True)
    workers = min(int(image_cfg.get("workers", 8)), max(1, len(index)))
    written_rows = 0
    wrote_header = False
    previous_gray: np.ndarray | None = None
    previous_timestamp: pd.Timestamp | None = None

    with ThreadPoolExecutor(max_workers=workers) as executor:
        for start in range(0, len(index), batch_size):
            batch = index.iloc[start : start + batch_size].copy()
            features, previous_gray, previous_timestamp = _stream_feature_batch(
                batch,
                data_cfg,
                executor,
                previous_gray,
                previous_timestamp,
            )
            if len(features) != len(batch):
                extracted_paths = set(features["source_path"].astype(str)) if not features.empty else set()
                failed_paths = batch.loc[~batch["source_path"].astype(str).isin(extracted_paths), "source_path"].astype(str).tolist()
                preview = ", ".join(failed_paths[:3])
                suffix = "" if len(failed_paths) <= 3 else ", ..."
                raise RuntimeError(
                    f"Failed to extract physical features for {len(failed_paths)} indexed image(s): {preview}{suffix}"
                )
            expected_keys = {
                (pd.Timestamp(row.timestamp), str(row.source_path))
                for row in batch.itertuples(index=False)
            }
            actual_keys = {
                (pd.Timestamp(row.timestamp), str(row.source_path))
                for row in features.itertuples(index=False)
            }
            if actual_keys != expected_keys:
                raise RuntimeError("Physical feature batch does not match the image index")
            if not features.empty:
                features.to_csv(partial, mode="a", header=not wrote_header, index=False)
                wrote_header = True
                written_rows += len(features)
            completed = min(start + len(batch), len(index))
            if completed == len(index) or completed % (batch_size * 25) == 0:
                logger.info("Streaming image feature progress: %d / %d", completed, len(index))

    if not wrote_header:
        raise RuntimeError("No physical image feature rows were generated")
    _write_image_feature_metadata(
        output,
        image_cfg,
        written_rows,
        image_index=image_index,
        data_cfg=data_cfg,
        feature_path=partial,
        metadata_path=metadata_partial,
    )
    _publish_image_feature_cache(
        output,
        partial,
        metadata_path,
        metadata_partial,
        index_path=index_path,
        index_partial=index_partial,
    )
    return written_rows


def build_physical_image_features(
    data_cfg: dict[str, Any],
    *,
    images: list[tuple[pd.Timestamp, Path]] | None = None,
    output_path: str | Path | None = None,
    force: bool = False,
) -> pd.DataFrame:
    image_cfg = data_cfg["image"]
    output = Path(output_path or data_cfg["paths"]["image_feature_path"])
    meta_path = output.with_suffix(".meta.json")
    if output.exists() and meta_path.exists() and not force:
        img = pd.read_csv(output)
        img["timestamp"] = pd.to_datetime(img["timestamp"])
        if "cloud_thickness_proxy" not in img.columns and "source_path" in img.columns:
            image_cfg = data_cfg["image"]
            tasks = [(str(path), image_cfg) for path in img["source_path"]]
            workers = min(int(image_cfg.get("workers", 8)), max(1, len(tasks)))
            rows = _map_tasks_in_batches(tasks, workers, _thickness_task)
            img["cloud_thickness_proxy"] = rows
            img.to_csv(output, index=False)
        required = {
            "cloud_coverage_proxy",
            "cloud_thickness_proxy",
            "sun_region_cloud_ratio_physical",
            "cloud_flow_speed_mean",
            "cloud_flow_toward_sun",
        }
        if required.issubset(img.columns):
            return img.sort_values("timestamp").reset_index(drop=True)

    if images is None:
        images = iter_timestamped_images(
            image_cfg["source_dir"],
            sample_frequency=image_cfg.get("sample_frequency"),
        )
    if not images:
        raise FileNotFoundError(f"No timestamped image files found for physical feature extraction: {image_cfg.get('source_dir')}")
    image_df = pd.DataFrame({"timestamp": [ts for ts, _ in images], "source_path": [str(path) for _, path in images]})
    solar = _solar_positions(image_df["timestamp"], data_cfg)
    image_df = image_df.merge(solar, on="timestamp", how="left")
    tasks = [
        (str(row.timestamp), row.source_path, float(row.solar_azimuth), float(row.solar_elevation), image_cfg)
        for row in image_df.itertuples(index=False)
    ]
    workers = min(int(image_cfg.get("workers", 8)), max(1, len(tasks)))
    rows = [row for row in _map_tasks_in_batches(tasks, workers, _base_feature_task) if row is not None]
    if not rows:
        raise RuntimeError("No physical image feature rows were generated")
    features = pd.DataFrame(rows).sort_values("timestamp").drop_duplicates("timestamp", keep="first").reset_index(drop=True)
    if bool(image_cfg.get("enable_flow", True)):
        features = _attach_flow(features, image_cfg)
    else:
        features["cloud_flow_dx_mean"] = 0.0
        features["cloud_flow_dy_mean"] = 0.0
        features["cloud_flow_speed_mean"] = 0.0
        features["cloud_flow_toward_sun"] = 0.0
        features["cloud_flow_valid"] = 0
    output.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(output, index=False)
    _write_image_feature_metadata(
        output,
        image_cfg,
        len(features),
        image_index=pd.DataFrame(
            {
                "timestamp": [timestamp for timestamp, _ in images],
                "source_path": [str(path) for _, path in images],
            }
        ),
        data_cfg=data_cfg,
    )
    return features


def write_image_feature_qa(
    data_cfg: dict[str, Any],
    image_features: pd.DataFrame,
    output_dir: str | Path,
    *,
    n_samples: int = 9,
) -> list[str]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if image_features.empty or "source_path" not in image_features.columns:
        return []
    sample = image_features.sort_values("timestamp").iloc[
        np.linspace(0, len(image_features) - 1, min(n_samples, len(image_features)), dtype=int)
    ]
    paths: list[str] = []
    for row in sample.itertuples(index=False):
        try:
            unwrapped, _ = _read_unwrapped(Path(row.source_path), data_cfg["image"])
        except OSError:
            continue
        cloud, _, _ = _cloud_mask(unwrapped)
        panel = Image.fromarray(unwrapped)
        draw = ImageDraw.Draw(panel)
        if int(row.sun_region_valid):
            r = int(data_cfg["image"].get("sun_roi_radius_px", 12))
            x = float(row.sun_x)
            y = float(row.sun_y)
            draw.ellipse((x - r, y - r, x + r, y + r), outline=(255, 64, 64), width=2)
            draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=(255, 0, 0))
        cloud_rgb = np.zeros_like(unwrapped)
        cloud_rgb[cloud] = (255, 255, 255)
        combined = Image.new("RGB", (panel.width * 2, panel.height))
        combined.paste(panel, (0, 0))
        combined.paste(Image.fromarray(cloud_rgb), (panel.width, 0))
        out = output / f"qa_{pd.Timestamp(row.timestamp).strftime('%Y%m%d_%H%M%S')}.png"
        combined.save(out)
        paths.append(str(out))
    return paths
