"""Fisheye sky-camera lens undistortion (lat/lon unwrap)."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np


@dataclass(frozen=True)
class FisheyeCircle:
    cx: float
    cy: float
    radius: float


def circle_from_three_points(points: list[list[float]] | tuple[tuple[float, float], ...]) -> FisheyeCircle:
    if len(points) != 3:
        raise ValueError("fisheye correction requires exactly three marker points")
    (x1, y1), (x2, y2), (x3, y3) = [(float(x), float(y)) for x, y in points]
    a = 2.0 * (x2 - x1)
    b = 2.0 * (y2 - y1)
    c = x2**2 + y2**2 - x1**2 - y1**2
    d = 2.0 * (x3 - x1)
    e = 2.0 * (y3 - y1)
    f = x3**2 + y3**2 - x1**2 - y1**2
    det = a * e - b * d
    if abs(det) < 1e-9:
        raise ValueError("fisheye marker points are collinear")
    cx = (c * e - b * f) / det
    cy = (a * f - c * d) / det
    radius = float(np.hypot(cx - x1, cy - y1))
    return FisheyeCircle(cx=cx, cy=cy, radius=radius)


def default_three_points(width: int, height: int, radius_ratio: float) -> list[list[float]]:
    side = float(min(width, height))
    cx = (width - 1) / 2.0
    cy = (height - 1) / 2.0
    radius = side * float(radius_ratio)
    return [[cx - radius, cy], [cx + radius, cy], [cx, cy - radius]]


@lru_cache(maxsize=16)
def _latlon_maps(
    input_width: int,
    input_height: int,
    output_width: int,
    output_height: int,
    cx: float,
    cy: float,
    radius: float,
) -> tuple[np.ndarray, np.ndarray]:
    x = np.arange(output_width, dtype=np.float32)
    y = np.arange(output_height, dtype=np.float32)
    xx, yy = np.meshgrid(x, y)

    azimuth = (xx / float(output_width)) * (2.0 * np.pi)
    zenith = (yy / max(float(output_height - 1), 1.0)) * (np.pi / 2.0)
    radial = (zenith / (np.pi / 2.0)) * float(radius)

    map_x = (float(cx) + radial * np.sin(azimuth)).astype(np.float32)
    map_y = (float(cy) - radial * np.cos(azimuth)).astype(np.float32)
    invalid = (map_x < 0) | (map_x >= input_width) | (map_y < 0) | (map_y >= input_height)
    map_x[invalid] = -1
    map_y[invalid] = -1
    return map_x, map_y


def crop_center_square(rgb: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    side = min(h, w)
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    return rgb[y0 : y0 + side, x0 : x0 + side]


def undistort_fisheye_latlon(
    rgb: np.ndarray,
    *,
    marker_points: list[list[float]] | None = None,
    radius_ratio: float = 0.47,
    output_width: int = 320,
    output_height: int = 160,
) -> tuple[np.ndarray, FisheyeCircle]:
    square = crop_center_square(rgb)
    resized = cv2.resize(square, (output_width, output_width), interpolation=cv2.INTER_AREA)
    h, w = resized.shape[:2]
    points = marker_points or default_three_points(w, h, radius_ratio)
    circle = circle_from_three_points(points)
    map_x, map_y = _latlon_maps(w, h, output_width, output_height, circle.cx, circle.cy, circle.radius)
    unwrapped = cv2.remap(
        resized,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    return unwrapped, circle
