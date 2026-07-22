"""Sky-camera physical cloud/sun-ROI feature extraction (fisheye-unwrapped)."""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import pvlib
from PIL import Image, ImageDraw

from solar_power_forecast.data.fisheye import undistort_fisheye_latlon


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
IMAGE_STEM_RE = re.compile(r"^(?P<date>\d{4}-\d{2}-\d{2})_(?P<h>\d{2})-(?P<m>\d{2})-(?P<s>\d{2})$")
COMPACT_IMAGE_STEM_RE = re.compile(r"^(?P<ymd>\d{8})(?P<h>\d{2})(?P<m>\d{2})(?P<s>\d{2})$")


def _image_timestamp(path: Path) -> pd.Timestamp | None:
    match = IMAGE_STEM_RE.match(path.stem)
    if match:
        return pd.Timestamp(f"{match.group('date')} {match.group('h')}:{match.group('m')}:{match.group('s')}")
    compact = COMPACT_IMAGE_STEM_RE.match(path.stem)
    if compact:
        ymd = compact.group("ymd")
        return pd.Timestamp(f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:8]} {compact.group('h')}:{compact.group('m')}:{compact.group('s')}")
    return None


def iter_timestamped_images(root: str | Path) -> list[tuple[pd.Timestamp, Path]]:
    root = Path(root)
    images: list[tuple[pd.Timestamp, Path]] = []
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS:
            continue
        if path.name.startswith("._"):
            continue
        ts = _image_timestamp(path)
        if ts is not None:
            images.append((ts, path))
    return sorted(images, key=lambda item: item[0])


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


def _base_feature_task(task: tuple[str, str, float, float, dict[str, Any]]) -> dict[str, Any] | None:
    ts_raw, path_raw, solar_azimuth, solar_elevation, image_cfg = task
    ts = pd.Timestamp(ts_raw)
    path = Path(path_raw)
    try:
        unwrapped, circle = _read_unwrapped(path, image_cfg)
    except OSError:
        return None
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
    }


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


def _thickness_task(task: tuple[str, dict[str, Any]]) -> float:
    path_raw, image_cfg = task
    try:
        unwrapped, _ = _read_unwrapped(Path(path_raw), image_cfg)
        cloud, _, _ = _cloud_mask(unwrapped)
        return _cloud_thickness_proxy(unwrapped, cloud)
    except OSError:
        return 0.0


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
    if workers <= 1:
        flow_df = pd.DataFrame([_flow_task(task) for task in tasks])
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            flow_df = pd.DataFrame(list(executor.map(_flow_task, tasks, chunksize=64)))
    return pd.concat([features.reset_index(drop=True), flow_df], axis=1)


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
            if workers <= 1:
                rows = [_thickness_task(task) for task in tasks]
            else:
                with ThreadPoolExecutor(max_workers=workers) as executor:
                    rows = list(executor.map(_thickness_task, tasks, chunksize=64))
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
        images = iter_timestamped_images(image_cfg["source_dir"])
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
    if workers <= 1:
        rows = [row for task in tasks if (row := _base_feature_task(task)) is not None]
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            rows = [row for row in executor.map(_base_feature_task, tasks, chunksize=64) if row is not None]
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
    meta_path.write_text(
        json.dumps(
            {
                "feature_version": "physical_sun_flow_v1",
                "rows": int(len(features)),
                "image_config": image_cfg,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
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
